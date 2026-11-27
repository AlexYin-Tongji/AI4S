import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import BaseModel

from rsi.kb.manager import KnowledgeBase
from rsi.m0.public_data import AcquisitionPlan, FileAssessment, PublicDataAcquirer
from rsi.types import CallerContext, ModuleRole


class Scope(BaseModel):
    region: str = "深圳"


CSV = b"power_kw,price_yuan\n15,3\n22,5\n"
DESCRIPTION = "Measured charging power and prices from field instruments at Shenzhen EV stations."


def setup_project(tmp_path, monkeypatch, *, allowed=True, relevant=True):
    kb = KnowledgeBase("pilot", tmp_path / "pilot")
    charter = SimpleNamespace(scope=Scope(), axioms=[], query_raw="深圳充电桩测量结果")
    monkeypatch.setattr(kb.t0, "get_charter", lambda ctx: charter)
    objective = SimpleNamespace(objective_id="obj_test", problem_statement="Power & prices", human_data_request=None)
    planner = AsyncMock(return_value=AcquisitionPlan(public_data_allowed=allowed, search_query="EV charging",
                       required_fields=["power", "price"], numeric_fields=["power", "price"],
                       required_units={"power": "kW"}, reason="地区与观测口径匹配"))
    assessor = AsyncMock(return_value=SimpleNamespace(quarantine_verified=True, data=FileAssessment(
        fits_research_scope=relevant, observed_data=True, column_mapping={"power": "power_kw", "price": "price_yuan"},
        column_units={"power_kw": "kW"}, supporting_metadata_quote=DESCRIPTION, reason="实地充电设施观测")))
    llm = SimpleNamespace(privileged=SimpleNamespace(complete_structured=planner),
                          quarantined=SimpleNamespace(extract_structured=assessor))
    return kb, objective, llm


def catalog_handler(request, *, license_id="cc-by-4.0", checksum=None, target="zenodo", raw=CSV):
    digest = checksum if checksum is not None else "md5:" + hashlib.md5(raw, usedforsecurity=False).hexdigest()
    if request.url.path == "/api/records":
        hits = [{"id": 42, "metadata": {"title": "Shenzhen EV field data", "description": DESCRIPTION,
                  "resource_type": {"type": "dataset"}, "access_right": "open", "license": {"id": license_id}},
                 "files": [{"key": "data.csv", "size": len(raw), "checksum": digest}]}]
        return httpx.Response(200, json={"hits": {"hits": hits if target == "zenodo" else []}})
    if request.url.path == "/api/search":
        items = [{"global_id": "doi:10.7777/DVN/X", "name": "EV measurements", "description": DESCRIPTION}]
        return httpx.Response(200, json={"data": {"items": items if target == "dataverse" else []}})
    if request.url.path == "/api/datasets/:persistentId/":
        ver = {"versionState": "RELEASED", "license": {"name": "CC0 1.0"}, "files": [{
            "restricted": False, "dataFile": {"id": 7, "filename": "data.tab", "originalFileName": "data.csv",
                                              "filesize": 32, "originalFileSize": len(raw)}}]}
        return httpx.Response(200, json={"data": {"latestVersion": ver}})
    if request.url.path == "/api/access/datafile/7":
        assert request.url.params.get("format") == "original"
        return httpx.Response(303, headers={"Location": "https://example.s3.us-east-1.amazonaws.com/object"})
    if request.url.path in {"/api/records/42/files/data.csv/content", "/object"}:
        return httpx.Response(200, content=raw)
    raise AssertionError(f"Unexpected request: {request.url}")


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["zenodo", "dataverse"])
async def test_acquires_valid_public_bytes_and_provenance_once(tmp_path, monkeypatch, target):
    kb, obj, llm = setup_project(tmp_path, monkeypatch)
    acquirer = PublicDataAcquirer(kb, llm, transport=httpx.MockTransport(lambda r: catalog_handler(r, target=target)))
    one = await acquirer.acquire(obj)
    assert one.status == "ACQUIRED" and one.provenance.column_mapping == {"power":"power_kw", "price":"price_yuan"}
    assert one.provenance.license_id == ("CC-BY-4.0" if target == "zenodo" else "CC0-1.0")
    repeat = await acquirer.acquire(obj)
    assert repeat.dataset_id == one.dataset_id
    ctx = CallerContext(role=ModuleRole.ANCHOR)
    assert len(kb.vault.list_entries(ctx)) == 1
    entry = kb.vault.list_entries(ctx)[0]
    assert entry.source_kind == "public_catalog" and entry.source_evidence == DESCRIPTION and entry.row_count == 2
    assert kb.vault.get_verified_path(ctx, entry.dataset_id).read_bytes() == CSV
    excluded = await acquirer.acquire(obj, seen_dataset_ids=[entry.dataset_id])
    assert excluded.status == "NO_MATCH"
    assert kb.ledger.list_events(stream="M0_PUBLIC_DATA")[-1].event_type == "NO_MATCH"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["license", "checksum", "html", "topic", "missing_column", "private_only", "unavailable",
                                  "alias", "text_mixed", "no_joint", "wrong_unit"])
async def test_open_data_refuses_unusable_evidence(tmp_path, monkeypatch, mode):
    kb, obj, llm = setup_project(tmp_path, monkeypatch, allowed=mode!="private_only", relevant=mode!="topic")
    if mode == "missing_column":
        llm.quarantined.extract_structured.return_value.data.column_mapping.pop("price")
    if mode == "alias":
        llm.quarantined.extract_structured.return_value.data.column_mapping["price"] = "power_kw"
    if mode == "wrong_unit":
        llm.quarantined.extract_structured.return_value.data.column_units["power_kw"] = "MW"

    def endpoint(request):
        if mode == "private_only":
            pytest.fail("Private data requirement should not query external catalogs")
        if mode == "unavailable":
            raise httpx.ConnectError("test provider unavailable", request=request)
        raw = {"html": b"<html>no observations</html>", "text_mixed": CSV + b"narrative,9\n",
               "no_joint": b"power_kw,price_yuan\n2,\n4,\n,3\n,5\n"}.get(mode, CSV)
        return catalog_handler(request, license_id="unknown" if mode == "license" else "cc0-1.0",
                               checksum="md5:bad" if mode == "checksum" else None,
                               raw=raw)

    out = await PublicDataAcquirer(kb, llm, transport=httpx.MockTransport(endpoint)).acquire(obj)
    assert out.status == ("UNAVAILABLE" if mode == "unavailable" else "NO_MATCH")
    assert not kb.vault.list_entries(CallerContext(role=ModuleRole.ANCHOR))


@pytest.mark.asyncio
async def test_fifth_replan_finds_original_measurement_in_second_file(tmp_path, monkeypatch):
    kb, obj, llm = setup_project(tmp_path, monkeypatch)
    plan = llm.privileged.complete_structured.return_value
    llm.privileged.complete_structured.side_effect = [
        plan.model_copy(update={"search_query": f"field study {i}"}) for i in range(1, 6)]
    searches, downloads = [], []

    def endpoint(request):
        if request.url.path == "/api/records":
            q = request.url.params["q"]
            searches.append(q)
            result = catalog_handler(request).json()
            record = result["hits"]["hits"][0]
            # One record keeps recurring, but its codebook is only downloaded once.
            record["files"] = [{"key": "codebook.csv", "size": 25}]
            if q == "field study 5":
                record["files"].append({"key": "data.csv", "size": len(CSV)})
            return httpx.Response(200, json=result)
        if request.url.path.endswith("/content"):
            downloads.append(request.url.path)
            if "codebook" in request.url.path:
                return httpx.Response(200, content=b"name,meaning\na,power\nb,price\n")
        return catalog_handler(request)

    out = await PublicDataAcquirer(kb, llm, transport=httpx.MockTransport(endpoint)).acquire(obj)
    assert out.status == "ACQUIRED" and len(searches) == 5
    assert len(downloads) == len(set(downloads)) == 2
    assert llm.quarantined.extract_structured.await_count == 1
    assert "field study 1" in llm.privileged.complete_structured.await_args.kwargs["user_prompt"]
