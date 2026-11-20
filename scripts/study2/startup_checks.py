"""Study-2 start-up checks (project.md §2.4): envpool and ale-py for the 26 games, W&B login. Prints JSON lines."""
import json, os, sys, contextlib, io

GAMES = ["Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone", "Boxing", "Breakout", "ChopperCommand",
         "CrazyClimber", "DemonAttack", "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo", "Krull",
         "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert", "RoadRunner", "Seaquest", "UpNDown"]
ALE_IDS = {"BankHeist": "bank_heist", "BattleZone": "battle_zone", "ChopperCommand": "chopper_command",
           "CrazyClimber": "crazy_climber", "DemonAttack": "demon_attack", "KungFuMaster": "kung_fu_master",
           "MsPacman": "ms_pacman", "PrivateEye": "private_eye", "RoadRunner": "road_runner", "UpNDown": "up_n_down"}


def envpool_check():
    import numpy as np, envpool
    out = {}
    for g in GAMES:
        try:
            e = envpool.make(f"{g}-v5", env_type="gymnasium", num_envs=1, batch_size=1, stack_num=1, noop_max=1,
                             use_fire_reset=False, repeat_action_probability=0.25, full_action_space=True,
                             episodic_life=False, reward_clip=False, max_episode_steps=27000)
            o, _ = e.reset()
            for _ in range(10):
                o, r, te, tr, _ = e.step(np.zeros(1, np.int32))
            out[g] = {"ok": True, "obs": list(o.shape), "n_actions": int(e.action_space.n)}
        except Exception as ex:  # noqa: BLE001
            out[g] = {"ok": False, "err": repr(ex)[:200]}
    return out


def ale_check():
    out = {}
    try:
        import ale_py
        from ale_py import ALEInterface, roms
    except Exception as ex:  # noqa: BLE001
        return {"import_error": repr(ex)[:200]}
    for g in GAMES:
        rid = ALE_IDS.get(g, g.lower())
        try:
            ale = ALEInterface()
            ale.setFloat("repeat_action_probability", 0.25)
            ale.loadROM(roms.get_rom_path(rid))
            s = ale.cloneState()
            ale.act(0)
            ale.restoreState(s)
            out[g] = {"ok": True, "n_legal": len(ale.getLegalActionSet())}
        except Exception as ex:  # noqa: BLE001
            out[g] = {"ok": False, "err": repr(ex)[:200]}
    return out


def wandb_check():
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            import wandb
            ok = bool(wandb.login(relogin=False, verify=True))
        return {"login_ok": ok}
    except Exception as ex:  # noqa: BLE001
        return {"login_ok": False, "err_type": type(ex).__name__}


if __name__ == "__main__":
    res = {"envpool": envpool_check(), "ale": ale_check(), "wandb": wandb_check()}
    ep = res["envpool"]; al = res["ale"]
    res["summary"] = {"envpool_ok": sum(v.get("ok", False) for v in ep.values()),
                      "ale_ok": sum(v.get("ok", False) for v in al.values() if isinstance(v, dict)),
                      "games": len(GAMES)}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(res["summary"]), json.dumps(res["wandb"]))
