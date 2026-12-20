"""Simulation-only routes. Serve an allowlist of local assets and stream rigid poses."""
import asyncio
import gzip
import json
from pathlib import Path
import struct

from aiohttp import web

from .presets import dispatch
from .skills import MAX_STEPS, catalog, compile_skills, decode

HERE = Path(__file__).resolve().parent
THREE = HERE.parent / "node_modules" / "three"


def geometry(model):
    """Pack the immutable compiled meshes once. Positions and faces are little-endian."""
    chunks, meshes, geoms = [], [], []
    for i in range(model.nmesh):
        v, n = model.mesh_vertadr[i], model.mesh_vertnum[i]
        f, count = model.mesh_faceadr[i], model.mesh_facenum[i]
        meshes.append({"name": model.mesh(i).name, "verts": int(n), "faces": int(count)})
        chunks.extend((model.mesh_vert[v:v+n].astype("<f4").tobytes(),
                       model.mesh_face[f:f+count].astype("<u4").tobytes()))
    for i in range(model.ngeom):
        geoms.append({"name": model.geom(i).name, "body": model.body(model.geom_bodyid[i]).name,
                      "mesh": int(model.geom_dataid[i]), "size": model.geom_size[i].tolist()})
    header = json.dumps({"meshes": meshes, "geoms": geoms}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return gzip.compress(struct.pack("<I", len(header)) + header + b"".join(chunks), compresslevel=2)


def register(app, ctrl):
    files = {
        "sim.css": HERE / "sim.css", "viewer.js": HERE / "viewer.js",
        "scene.js": HERE / "scene.js", "editor.js": HERE / "editor.js",
        "three.module.min.js": THREE / "build/three.module.min.js",
        "three.core.min.js": THREE / "build/three.core.min.js",
        "OrbitControls.js": THREE / "examples/jsm/controls/OrbitControls.js",
        "RoundedBoxGeometry.js": THREE / "examples/jsm/geometries/RoundedBoxGeometry.js",
    }
    if not files["three.module.min.js"].is_file():
        raise RuntimeError("Run npm ci to install the simulator viewer")
    packed = geometry(ctrl.robot.model)

    async def file(request):
        path = files.get(request.match_info["name"])
        if not path:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def model(request):
        return web.Response(body=packed, content_type="application/octet-stream",
                            headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})

    async def poses(request):
        ws = web.WebSocketResponse(heartbeat=15)
        await ws.prepare(request)
        await ws.send_json({"cloud": bool(ctrl.api_key)})

        async def send_frames():
            previous = None
            try:
                while not ctrl._closing and not ws.closed:
                    frame = ctrl.robot.frame()
                    frame["busy"] = ctrl._busy() or ctrl._blocked()
                    if frame != previous:
                        await ws.send_str(json.dumps(frame, separators=(",", ":")))
                        previous = frame
                    await asyncio.sleep(1/40)
            finally:
                await ws.close()

        sender = asyncio.create_task(send_frames())
        try:
            # Drain close and pong frames even on this one-way stream.
            async for _ in ws:
                pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        return ws

    async def reset(request):
        if ctrl._busy() or ctrl._blocked() or ctrl._motion_lock.locked():
            return web.json_response({"error": "Park the arm before resetting a running command."}, status=409)
        ctrl._preempt()
        ctrl.robot.reset()
        ctrl.latest_frame_data_url = None
        ctrl.transcript.clear()
        ctrl.last_sequence = []
        await ctrl.broadcast_ui("reset", {})
        ctrl._words = ""
        return web.json_response({"ok": True})

    async def library(request):
        return web.json_response({"presets": catalog(), "max_steps": MAX_STEPS,
                                  "previous": ctrl.last_sequence}, headers={"Cache-Control": "no-store"})

    async def run(request):
        epoch = ctrl.epoch
        try:
            body = await request.json()
            if epoch != ctrl.epoch or ctrl._busy() or ctrl._blocked() or ctrl._motion_lock.locked():
                return web.json_response({"ok": False, "error": "Robot busy or inhibited"}, status=409)
            if type(body) is dict and set(body) == {"updates"}:
                rows = body["updates"]
                if type(rows) is not list or not rows or not all(type(r) is list for r in rows):
                    raise ValueError("Supply a list of step, key, value triples.")
                plan = decode([["set", *r] for r in rows], ctrl.last_sequence)
            elif body == {"repeat": True} and body["repeat"] is True:
                plan = decode(["again"], ctrl.last_sequence)
            else:
                plan = compile_skills(body)
        except (ValueError, RecursionError) as exc:
            return web.json_response({"ok": False, "error": str(exc)[:180]}, status=400)
        task = asyncio.create_task(dispatch(ctrl, ctrl.epoch, plan=plan))
        ctrl.active_cook_task = task
        return await ctrl._wait_for_task(task)

    async def live_script(request):
        return web.FileResponse(HERE.parent / "live.js", headers={"Cache-Control": "no-cache"})

    app.router.add_get("/live.js", live_script)
    app.router.add_get("/sim/api/skills", library)
    app.router.add_post("/sim/api/skills", run)
    app.router.add_get("/sim/assets/{name}", file)
    app.router.add_get("/sim/model", model)
    app.router.add_get("/sim/poses", poses)
    app.router.add_post("/sim/reset", reset)
