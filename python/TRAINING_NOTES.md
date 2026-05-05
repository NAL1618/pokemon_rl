## FireRed RL Training Notes

### Available curriculum stages

- `bedroom_center`: move from the spawn area to the center of the bedroom
- `bedroom_door_approach`: move from the spawn area to the tile before the bedroom exit
- `bedroom_exit_transition`: step through the bedroom door and land on the next stable tile
- `upstairs_landing`: stabilize on the upstairs floor after leaving the bedroom
- `top_of_stairs`: navigate to the top of the stairs
- `stairs_transition`: descend the stairs and land on the next stable tile
- `downstairs_anchor`: stabilize downstairs after the stair transition
- `house_exit_approach`: move to the tile before leaving the house
- `house_exit_transition`: step outside and land on the next stable outdoor tile
- `pallet_spawn_anchor`: stabilize outside the house
- `pallet_north_path`: move toward the north path in Pallet Town
- `oak_trigger_approach`: reach the approach area for the Professor Oak event

### Train a stage

```powershell
venv\Scripts\python.exe python\train.py --stage bedroom_center --timesteps 100000
```

### Continue training from an existing checkpoint

```powershell
venv\Scripts\python.exe python\train.py --stage bedroom_center --timesteps 50000 --load-model models\ppo_firered_bedroom_center
```

### Automatically warm start from the previous curriculum stage

```powershell
venv\Scripts\python.exe python\train.py --stage bedroom_exit_transition --timesteps 100000 --auto-load-previous-stage
```

### Early stop after repeated success

```powershell
venv\Scripts\python.exe python\train.py --stage bedroom_door_approach --timesteps 100000 --early-stop-success-streak 10
```

### Use a longer BizHawk state timeout if you may pause or click the emulator

```powershell
venv\Scripts\python.exe python\train.py --stage bedroom_door_approach --timesteps 100000 --state-timeout 20
```

### Warm start and early stop together

```powershell
venv\Scripts\python.exe python\train.py --stage bedroom_exit_transition --timesteps 100000 --auto-load-previous-stage --early-stop-success-streak 10
```

### Evaluate a checkpoint

```powershell
venv\Scripts\python.exe python\test.py --stage bedroom_center --deterministic
```

### List stages

```powershell
venv\Scripts\python.exe python\train.py --list-stages
```

### Before the next run

- Make sure BizHawk is open with FireRed loaded
- Make sure `bridge.lua` is running in BizHawk
- Make sure savestate slot 1 is the exact intended curriculum spawn
- Watch `state.json` while pressing movement keys manually once to confirm `x`, `y`, and `mapId` look stable
- Increase `--state-timeout` if you expect to briefly pause or interact with the emulator during training
- Fill in the placeholder `0` values in `curriculum.py` before training later stages
- If the agent learns nonsense behavior, verify the bridge memory reads before tuning PPO
