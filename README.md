# DeepMimic u MuJoCo-u (MVA Robotics)

Reimplementacija rada *DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based
Character Skills* (Peng i saradnici, SIGGRAPH 2018) u MuJoCo-u i PyTorch-u. Cilj je da
humanoid nauči **backflip** imitacijom mocap klipa, uz RSI i rano prekidanje epizode (ET).

- Sažetak rada i odstupanja naše implementacije: [docs/paper_summary.md](docs/paper_summary.md)
- Plan, odluke o dizajnu, postojeće implementacije: [docs/plan.md](docs/plan.md)

## Podešavanje (Ubuntu / WSL2)

```bash
git clone <url-ovog-repoa> ~/deepmimic && cd ~/deepmimic
conda env create -f environment.yml
chmod +x run.sh scripts/*.sh
./scripts/setup_data.sh
```

Provera (treba da ispiše `True` i verziju MuJoCo-a):
```bash
./run.sh python -c "import torch, mujoco; print(torch.cuda.is_available(), mujoco.__version__)"
```

Sve Python komande se pokreću preko `./run.sh`, koji aktivira conda okruženje `deepmimic` i
dodaje koren repoa u `PYTHONPATH`.

## Struktura

| Putanja | Sadržaj |
|---|---|
| `deepmimic/` | Implementacija: model, mocap, nagrada, okruženje, PPO (u izradi) |
| `assets/humanoid3d.xml` | Generisani MJCF model (ne menjati ručno; pravi ga `deepmimic/character.py`) |
| `tests/` | Testovi pojedinačnih modula |
| `configs/` | YAML konfiguracije eksperimenata |
| `scripts/` | Pokretanje: preuzimanje podataka, treniranje, evaluacija |
| `tools/simtool.py` | Pregled, render i manipulacija MuJoCo scena (debug) |
| `docs/` | Sažetak rada, plan |
| `third_party/` | Originalni podaci (nije u git-u, puni ga `scripts/setup_data.sh`) |
| `runs/` | Rezultati treniranja (nije u git-u) |
| `debug/` | Slike i videi iz `simtool`-a (nije u git-u) |

## Podaci i licence

| Izvor | Šta koristimo | Licenca |
|---|---|---|
| [xbpeng/DeepMimic](https://github.com/xbpeng/DeepMimic) | skelet `humanoid3d.txt`, mocap klipovi, PD pojačanja, PPO hiperparametri (referenca) | MIT |
| [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) data arhiva | MJCF model DeepMimic humanoida (`assets/humanoid/humanoid.xml`) i mocap klipovi (`motions/humanoid/*.pkl`) | Apache 2.0 (`motions/humanoid/sie` je CC BY-NC, ne koristimo) |

**MimicKit podaci se preuzimaju ručno.** Link je u [MimicKit README-u](https://github.com/xbpeng/MimicKit#installation), korak „Download assets and motion data“. Arhivu `MimicKit_Data.zip` raspakuj tako da postoji `third_party/MimicKit_Data/motions/humanoid/humanoid_backflip.pkl`:
```bash
cd ~/deepmimic && unzip -q /mnt/c/Users/<windows-korisnik>/Downloads/MimicKit_Data.zip -d third_party/
```
Detaljan pregled sadržaja: `docs/plan.md`, sekcija „MimicKit podaci“.

Brzi pregled backflip klipa (privremena scena i konverzija; trajni put dolazi sa P1/P2):
```bash
./run.sh python tools/simtool.py view --model debug/preview_scene.xml --traj debug/backflip_ref.npz
```

## Implementacija

### P1 — model humanoida i PD kontrola

| Fajl | Šta radi |
|---|---|
| `deepmimic/character.py` | MimicKit `humanoid.xml` → `assets/humanoid3d.xml`: hinge trojke postaju `ball` zglobovi (prigušenje = kd), motori sa ograničenjem momenta, kp u `<custom>`, pod, svetlo, 600 Hz, `implicitfast`, poza `stand` (keyframe 0). Takođe `actuated_joints()` i `stand_dof()` (raspored 28 dof-ova) |
| `deepmimic/pd.py` | `PDController`: `set_target(dof28)` jednom po koraku politike, `apply(data)` pre svakog `mj_step` |
| `deepmimic/rotations.py` | kvaternioni `(w,x,y,z)` i exp-map, vektorizovano |
| `deepmimic/mjutil.py` | zajedničke pomoćne funkcije (visina tela, imena) |
| `scripts/check_character.py` | pravi model, proverava strukturu, test stajanja sa i bez PD-a, meri brzinu |
| `tests/test_rotations.py` | rotacije u poređenju sa MuJoCo funkcijama (`mju_mulQuat`, `mju_subQuat`, ...) |

```bash
./run.sh python -m deepmimic.character          # samo (ponovo) napravi assets/humanoid3d.xml
./run.sh python scripts/check_character.py      # P1 test: struktura, stajanje, brzina
./run.sh python tests/test_rotations.py         # testovi rotacija
./run.sh python tools/simtool.py view --model assets/humanoid3d.xml        # fizika bez PD-a: lik pada
./run.sh python tools/simtool.py view --model assets/humanoid3d.xml --pd   # PD drži 'stand'; Ctrl + desni klik i povlačenje gura telo
./run.sh python tools/simtool.py render --model assets/humanoid3d.xml --traj debug/stand_pd.npz --ref debug/stand_nopd.npz --out debug/p1.png
```

## Alati

### `tools/simtool.py` — pregled i debug simulacije

| Komanda | Šta radi |
|---|---|
| `./run.sh python tools/simtool.py info --model <xml>` | mase, visina, zglobovi, aktuatori |
| `./run.sh python tools/simtool.py render --model <xml> --traj <npz> --out debug/x.png` | mreža kadrova (PNG) |
| `./run.sh python tools/simtool.py render --model <xml> --traj <npz> --video --out debug/x.mp4` | video |
| `./run.sh python tools/simtool.py render ... --ref <npz>` | simulacija levo, referenca desno |
| `./run.sh python tools/simtool.py scene --model <xml> --hold --seconds 2 --out debug/s.npz` | simulacija iz zadatog stanja; `--set zglob=v`, `--push telo:fx,fy,fz:t0:dt`, `--lift h` |
| `./run.sh python tools/simtool.py view --model <xml> [--traj <npz>]` | interaktivni prozor; bez `--traj` radi fizika (`Space` pauza, `Ctrl` + desni klik i povlačenje gura telo) |

Trajektorija (`.npz`) sadrži `qpos (T, nq)`, opciono `qvel (T, nv)` i `fps`.

## Status

| Paket | Stanje |
|---|---|
| Okruženje, podaci, debug alati | ✅ |
| MimicKit podaci preuzeti i analizirani; D0 i D1 (a) doneti | ✅ |
| P1 model humanoida (MimicKit XML → `ball` zglobovi + PD) | ✅ stoji uz PD 3 s, oko 1050 koraka politike/s po procesu |
| P2 mocap | ⏳ sledeće |
| P3 nagrada i stanje | — |
| P4 okruženje | — |
| P5 PPO | — |
| P6 treniranje (walk → backflip) | — |
| P7 evaluacija, poster | — |
