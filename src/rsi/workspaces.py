"""Resolve durable project locations while retaining the original default directory layout."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from fnmatch import fnmatchcase
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


class WorkspaceConflict(ValueError):
    """A requested path is occupied, overlaps another project, or lost its ownership marker."""


class ProjectCatalog:
    marker_name = "rsi-project.json"
    reserved_names = (
        "rsi-project.json", "ui_meta.json", "m0_session.json", "kb.sqlite3*", "charter_v0.json",
        "calibration_package_r*.md", "exploratory_evidence_report.md", "vault", "models", "runs", "traces", "experiments",
    )

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self.defaults = self.data_dir / "projects"
        self.db_path = self.data_dir / "project_locations.sqlite3"

    @contextmanager
    def _connect(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS projects (project_id TEXT PRIMARY KEY COLLATE NOCASE, "
                           "path TEXT NOT NULL UNIQUE, owner TEXT NOT NULL)")
                yield db

    @staticmethod
    def validate_id(project_id: str) -> str:
        if (not re.fullmatch(r"[\w-][\w.-]{0,127}", project_id) or
                project_id.endswith(".") or Path(project_id).is_reserved()):
            raise ValueError("项目编号只能含字母、数字、下划线、连字符和内部句点。")
        return project_id

    def locations(self) -> dict[str, Path]:
        locations = {p.name: p for p in self.defaults.iterdir() if p.is_dir()} if self.defaults.is_dir() else {}
        if self.db_path.exists():
            with self._connect() as db:
                locations.update((r["project_id"], Path(r["path"])) for r in db.execute("SELECT * FROM projects"))
        return locations

    def resolve(self, project_id: str) -> Path:
        self.validate_id(project_id)
        if self.db_path.exists():
            with self._connect() as db:
                record = db.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
            if record:
                path = Path(record["path"])
                if record["project_id"] != project_id:
                    raise WorkspaceConflict(f"项目编号大小写应与已注册编号一致：{record['project_id']}")
                try:
                    marker = path / self.marker_name
                    if path.resolve() != path or marker.resolve() != path / self.marker_name:
                        raise WorkspaceConflict("项目目录或目录标记已重定向。")
                    meta = json.loads(marker.read_text(encoding="utf-8"))
                    if not isinstance(meta, dict) or meta.get("owner") != record["owner"] or meta.get("project_id") != record["project_id"]:
                        raise WorkspaceConflict("项目目录归属已改变，请恢复原项目目录。")
                except (OSError, json.JSONDecodeError) as exc:
                    raise WorkspaceConflict(f"项目目录不可用或缺少归属标记：{path}") from exc
                return path
        path = self.defaults / project_id
        if path.resolve() != path:
            raise WorkspaceConflict("默认项目目录已重定向。")
        return path

    def register(self, project_id: str, workspace_dir: Path | None = None) -> Path:
        self.validate_id(project_id)
        default = self.defaults / project_id
        requested = default if workspace_dir is None else Path(workspace_dir).expanduser()
        if not requested.is_absolute():
            raise ValueError("请输入项目所在机器上的绝对目录。")
        path = requested.resolve()
        if path != Path(os.path.abspath(requested)):
            raise WorkspaceConflict("项目目录不能通过符号链接或目录联接重定向。")
        source_root = Path(__file__).resolve().parents[2]
        system_dirs = [Path(os.environ[k]).resolve() for k in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData")
                       if os.environ.get(k)]
        if os.name != "nt":
            system_dirs.extend(Path(p) for p in ("/etc", "/usr", "/bin", "/sbin", "/lib", "/boot", "/dev", "/proc", "/sys"))
        if (path == Path(path.anchor) or path == Path.home().resolve() or path == source_root or
                any(path.is_relative_to(directory) for directory in system_dirs) or
                any(path.is_relative_to(source_root / sub) for sub in ("src", "tests", ".git", ".venv"))):
            raise WorkspaceConflict("请使用专门的科研目录，不能使用系统目录、用户主目录或工作台程序目录。")
        if self.data_dir.is_relative_to(path) or (
            path.is_relative_to(self.defaults) and path != default
        ) or path.is_relative_to(self.data_dir / "run_locks"):
            raise WorkspaceConflict("该目录是工作台的数据目录。请选择独立的项目目录。")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if ((default.exists() and (workspace_dir is None or path != default)) or
                    db.execute("SELECT 1 FROM projects WHERE project_id=?", (project_id,)).fetchone()):
                raise WorkspaceConflict("该项目编号已存在，请打开原项目或使用新的编号。")
            for row in db.execute("SELECT path FROM projects"):
                other = Path(row["path"])
                if other.is_relative_to(path) or path.is_relative_to(other):
                    raise WorkspaceConflict("该目录与现有科研项目重叠。")
            path.mkdir(parents=True, exist_ok=True)
            if any((ancestor / self.marker_name).is_file() for ancestor in path.parents):
                raise WorkspaceConflict("该目录位于另一个科研项目内。")
            conflicts = sorted(item.name for item in path.iterdir() if any(
                fnmatchcase(item.name.casefold(), pattern) for pattern in self.reserved_names))
            if conflicts:
                raise WorkspaceConflict("以下同名项目文件或目录已存在：" + "、".join(conflicts))
            inputs = safe_project_file(path, "inputs")
            if inputs.exists() and not inputs.is_dir():
                raise WorkspaceConflict("inputs 已存在且不是目录，请使用目录放置需挂载的 CSV。")
            if inputs.is_dir():
                for csv in inputs.glob("*.csv"):
                    safe_project_file(path, csv.relative_to(path).as_posix())
            owner = uuid4().hex
            marker = path / self.marker_name
            with marker.open("x", encoding="utf-8") as file:
                json.dump({"project_id": project_id, "owner": owner, "import_input_csv": workspace_dir is not None},
                          file, ensure_ascii=False, indent=2)
            try:
                db.execute("INSERT INTO projects VALUES (?,?,?)", (project_id, str(path), owner))
                db.commit()
            except Exception:
                marker.unlink(missing_ok=True)
                raise
        return path

    def input_directory(self, project_id: str) -> Path | None:
        if not self.db_path.is_file():
            return None
        with self._connect() as db:
            row = db.execute("SELECT path FROM projects WHERE project_id=?", (project_id,)).fetchone()
        if row is None:
            return None
        root = self.resolve(project_id)
        marker = json.loads((root / self.marker_name).read_text(encoding="utf-8"))
        return safe_project_file(root, "inputs") if marker.get("import_input_csv") else None


def safe_project_file(root: Path, relative: str) -> Path:
    path = root / relative
    root = root.resolve()
    if path.resolve() != path.absolute() or not path.resolve().is_relative_to(root):
        raise WorkspaceConflict("文件路径超出了项目目录或经过重定向。")
    return path


def write_json_file(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid4().hex[:12]}.tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
