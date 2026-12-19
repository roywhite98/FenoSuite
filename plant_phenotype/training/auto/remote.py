"""SSH transport for AutoTrain. Only the local client knows the SSH credentials."""
from copy import deepcopy
import json
from pathlib import Path
import posixpath
import shlex
import tempfile
import uuid
import zipfile

from .. import ssh_client as ssh
from ..bundle import build_bundle_zip
from . import read_json, save_json
from .planner import MODELS, save_plan

COMMAND = "-u -m plant_phenotype.training.auto.run --plan ../output/plan.json"


def _worker_command(py):
    # Keep the CLI compatible with existing remote jobs that still use the old bundle.
    return f"FENOSUITE_AUTO_SSH_WORKER=1 {py} {COMMAND}"


def _checked(client, command, log=None):
    code, out = ssh._run(client, command, line_callback=log, timeout=1800)
    if code:
        raise RuntimeError(out[-1500:] or f"SSH exit code {code}")


def _weights(plan, sftp, base, job, log, check):
    """Prefer existing host weights, then local cache, then the SMP download fallback."""
    for name, cfg in plan["configs"].items():
        model = cfg["model"]
        if name == "mobile_sam":
            remote = posixpath.join(base, "weights/mobile_sam.pt")
            local = Path(model["checkpoint"])
            if not ssh._remote_exists(sftp, remote) and local.is_file():
                remote = job + "/mobile_sam.pt"
                ssh._upload(sftp, local, remote, "MobileSAM", log, check)
            model["checkpoint"] = remote
        elif model.get("encoder_weights") == "imagenet":
            try:
                from huggingface_hub import try_to_load_from_cache
                from segmentation_models_pytorch.encoders import encoders
                encoder = model["encoder_name"]
                meta = encoders[encoder]["pretrained_settings"]["imagenet"]
                repo, revision = meta["repo_id"], meta["revision"]
                local = try_to_load_from_cache(repo, "model.safetensors", revision=revision)
            except (ImportError, KeyError, OSError):
                continue
            if not isinstance(local, str):
                continue
            cache = posixpath.join(sftp.normalize("."), ".cache/huggingface/hub",
                                   "models--" + repo.replace("/", "--"), "snapshots", revision, "model.safetensors")
            if ssh._remote_exists(sftp, cache):
                continue
            dest = job + "/" + encoder + ".safetensors"
            if not ssh._remote_exists(sftp, dest):
                ssh._upload(sftp, Path(local), dest, encoder, log, check)
            model["encoder_file"] = dest


def _upload_plan(plan, job, sftp):
    data = dict(plan, data_root=job + "/data")
    with sftp.open(job + "/output/plan.json", "wb") as f:
        f.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def profile_remote(target, plan, folder, log, check, auto_install):
    client = ssh.connect(target)
    try:
        ssh.prepare_remote_env(client, target, auto_install=auto_install, line_callback=log)
        sftp = client.open_sftp()
        base = ssh._resolve_remote_dir(sftp, target.remote_dir)
        job = posixpath.join(base, "jobs", "auto_" + uuid.uuid4().hex)
        q = shlex.quote(job)
        py = shlex.quote(target.python)
        _checked(client, f"mkdir -p {q}/output")
        with tempfile.TemporaryDirectory() as tmp:
            code = build_bundle_zip(Path(tmp) / "code.zip")
            ssh._upload(sftp, code, job + "/code.zip", "训练代码", log, check)
        remote = deepcopy(plan)
        remote["remote_preflight"] = True
        _weights(remote, sftp, base, job, log, check)
        _upload_plan(remote, job, sftp)
        check()
        _checked(client, f"cd {q} && {py} -m zipfile -e code.zip code && cd code && "
                         f"{_worker_command(py)} --profile-only", log)
        with sftp.open(job + "/output/plan.json", "rb") as f:
            result = json.loads(f.read())
        # Only the training host's device measurements and model availability
        # are authoritative here. Keep the locally reviewed file list intact.
        result.update(data_root=plan["data_root"], splits=plan["splits"], analysis=plan["analysis"])
        save_plan(folder, result)
        save_json(folder / "remote.json", dict(job_dir=job, target=target.display, python=target.python))
        return result
    finally:
        client.close()


def _upload_data(client, sftp, job, py, plan, log, check):
    # Upload exactly the reviewed files. Never include sibling runs, credentials or unrelated images.
    root = Path(plan["data_root"]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for split in ("train", "val", "test"):
                for pair in plan["splits"][split]:
                    check()
                    for relative in pair:
                        file = (root / relative).resolve()
                        z.write(file, file.relative_to(root).as_posix())
        ssh._upload(sftp, path, job + "/data.zip", "数据", log, check)
    _checked(client, f"cd {shlex.quote(job)} && {py} -m zipfile -e data.zip data && rm -f data.zip")


def run_remote(target, folder, log, check, *, resume=False, attach=False, detach=None):
    meta = read_json(folder / "remote.json")
    if target.display != meta["target"]:
        raise ValueError("SSH 服务器与预检时不一致。")
    job = meta["job_dir"]
    py = shlex.quote(meta["python"])
    plan = read_json(folder / "plan.json")
    output = job + "/output"
    client = ssh.connect(target)
    try:
        sftp = client.open_sftp()
        if not attach:
            if ssh._remote_exists(sftp, job + "/pid") and not ssh._remote_exists(sftp, job + "/exit_code"):
                alive, _ = ssh._run(client, f"cd {shlex.quote(job)} && kill -0 $(cat pid)", timeout=30)
                if alive == 0:
                    raise RuntimeError("任务仍在运行，请使用接管远端任务。")
            if resume and not ssh._remote_exists(sftp, output + "/state.json"):
                raise RuntimeError("远端没有可恢复的训练进度，请重新预检。")
            if not resume:
                if ssh._remote_exists(sftp, output + "/state.json"):
                    raise RuntimeError("已有进度，请继续上次自动训练。")
                _upload_data(client, sftp, job, py, plan, log, check)
                _upload_plan(plan, job, sftp)
            check()
            ssh.launch_remote_job(client, job, _worker_command(py) + (" --resume" if resume else ""))

        def watch():
            if detach is not None and detach.is_set():
                raise ssh.DetachedJob()
            check()

        def on_line(line):
            if line.startswith("@@AUTO "):
                event = json.loads(line[7:])
                if event["event"] == "round_done":
                    ssh.fetch_files(sftp, output, folder, [event["image"], "leaderboard.json"])
            log(line)

        def download():
            files = ["state.json", "leaderboard.json", "report.html", "best/best_model.pth", "best/runner_up.pth"]
            files.extend(f"{name}/history.json" for name in plan["configs"] if name in MODELS)
            ssh.fetch_files(sftp, output, folder, [f for f in files if ssh._remote_exists(sftp, output + "/" + f)])

        try:
            ssh.attach_job(client, sftp, job, py, on_line, watch)
        except RuntimeError as exc:
            if str(exc) == "cancelled":
                download()
            raise
        download()
        if not (folder / "best/best_model.pth").is_file():
            raise RuntimeError("远端任务没有生成最佳权重。")
    finally:
        client.close()
