# Plan implementacije — DeepMimic backflip u MuJoCo-u

**Cilj:** humanoid iz originalnog rada u MuJoCo-u uči `humanoid3d_backflip` imitacijom, uz
RSI i ET, sa PPO-om u PyTorch-u. Ako ostane vremena, dodaje se ablacija bez RSI (rad
pokazuje da tada nema punog salta, samo mali skok unazad).

Rokovi: poster 3. 12. 2026, izveštaj 18. 12. 2026.

## Činjenice iz originalnog repoa (`third_party/DeepMimic`)

| Šta | Vrednost | Izvor |
|---|---|---|
| Skelet | 15 zglobova: root, chest, neck, 2× hip/knee/ankle/shoulder/elbow/wrist(fixed); 8 sfernih + 4 revolute | `data/characters/humanoid3d.txt` |
| Koordinate | Y-up; x napred, z bočno (desni kuk z = +0.0849) | isto |
| Tela | sfere (root, chest, neck), kapsule (udovi), kutije (stopala); masa 45 kg | isto |
| PD (kp/kd) | chest 1000/100, neck 100/10, hip 500/50, knee 500/50, ankle 400/40, shoulder 400/40, elbow 300/30 | `data/controllers/humanoid3d_phase_rot_ctrl.txt` |
| Ograničenja momenta | chest 200, neck 50, hip 200, knee 150, ankle 90, shoulder 100, elbow 60 Nm | `humanoid3d.txt` |
| Frekvencije | politika 30 Hz, simulacija 600 Hz (10 × 2 substep-a) | `args/train_humanoid3d_backflip_args.txt` |
| ET | kontakt sa tlom bilo kog tela **osim stopala** (tela 0–4, 6–10, 12–14) | isto, `fall_contact_bodies` |
| Mocap format | red = `[dt, root_pos(3), root_quat(4), chest(4), neck(4), r_hip(4), r_knee(1), r_ankle(4), r_shoulder(4), r_elbow(1), l_hip(4), l_knee(1), l_ankle(4), l_shoulder(4), l_elbow(1)]` = 44 broja; kvaternioni su (w,x,y,z) u lokalnom okviru roditelja | `data/motions/*.txt` |
| Backflip klip | 29 kadrova × 0.0625 s ≈ 1.75 s, `"Loop": "wrap"` | `humanoid3d_backflip.txt` |
| PPO | γ 0.95, λ 0.95, clip 0.2, batch 4096, minibatch 256, fiksna σ = 0.05, actor 1024-512, init izlaza ×0.01, normalizacija prednosti sa clip-om ±4, actor lr 2e-6 / critic 5e-4 (SGD sa momentom) | `data/agents/ct_agent_humanoid_ppo.txt` |
| Istraživanje | udeo stohastičkih akcija 1.0 → 0.2 tokom 64M uzoraka | isto |

## Postojeće implementacije (istraženo 25. 11.)

| Repo | Šta ima | Upotrebljivost za nas |
|---|---|---|
| [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) (Apache 2.0, Peng, aktivno održavan) | `data/assets/humanoid/humanoid.xml`: **DeepMimic humanoid u MJCF-u**, Z-up, 13 tela, 28 hinge zglobova (sferni = trojka `_x/_y/_z`), kp/kd i ograničenja momenta kao u originalu (`stiffness`/`damping`/`actuatorfrcrange`). DeepMimic okruženje + PPO; engine-i Isaac Gym, Isaac Lab i **Newton** (GPU fizika nad MuJoCo-om). Mocap klipovi (`.pkl`) se preuzimaju posebno, sa linka u README-u | **Model: da.** Mocap: da, posle preuzimanja. Kod: referenca za poređenje i debug |
| [nv-tlabs/ASE](https://github.com/nv-tlabs/ASE) | `amp_humanoid.xml`, prethodnik istog modela (+ senzori, pod) | Zastareo; MimicKit je novija verzija |
| [mingfeisun/DeepMimic_mujoco](https://github.com/mingfeisun/DeepMimic_mujoco) | Nedovršen MJCF: većina zglobova zakomentarisana, grudi su `ball`, nema ruku i glave | Ne |
| MuJoCo Playground, LocoMuJoCo | Drugi humanoidi (dm_control, robotski) | Ne, nije DeepMimic skelet |

**Važni detalji MimicKit modela:**
- Ruke su u **T-pozi** u nultom položaju (duž ±y), a u originalnom DeepMimic skeletu vise nadole. Zato se originalni `.txt` klipovi ne mogu direktno pustiti na ovaj model (ramena traže retargeting). MimicKit-ovi `.pkl` klipovi su već prilagođeni.
- Format `.pkl` kadra: `[root_pos(3), root_rot kao exp-map(3), 28 dof-ova]`. Za sferne zglobove 3 dof-a su **exp-map (rotacioni vektor)**, ne tri Ojlerova ugla.
- Newton engine pri učitavanju **pretvara svaku hinge trojku u `ball` zglob** (`convert_3d_hinge_to_ball_joints=True`). Fizika je dakle sa sfernim zglobovima, kao u radu.
- `<joint stiffness=...>` je u MuJoCo-u pasivna opruga ka nultoj pozi, ne PD ka cilju. Za naš MuJoCo zato pretvaramo kp/kd u aktuatore.
- MimicKit-ov DeepMimic config odstupa od rada: drugačije težine nagrade (+ članovi za koren), ET po udaljenosti poze (1 m), simulacija na 240 Hz, epizoda 10 s.

## MimicKit podaci (`third_party/MimicKit_Data`, analizirano 25. 11.)

- Arhiva `MimicKit_Data.zip` (402 MB, 558 MB raspakovano). Licenca Apache 2.0, osim
  `motions/humanoid/sie` (CC BY-NC 4.0, Sony; ne koristimo).
- `assets/humanoid/humanoid.xml`: identičan onom u MimicKit git repou (razlika je samo u kraju reda).
- `motions/humanoid/*.pkl`: 23 klipa, kadar = `[root_pos(3), root_rot exp-map(3), 28 dof]` = 34.
  Sferni zglobovi su exp-map u redosledu zglobova iz XML-a; koleno i lakat su po jedan ugao.
  - `humanoid_backflip.pkl`: **wrap, 16 fps, 29 kadrova, 1.75 s**; koren ide 1.08 m unazad po
    ciklusu; visina korena 0.62–1.18 m; rotacija korena do 2.4 rad usred salta.
  - `humanoid_walk.pkl`: wrap, 120 fps, 125 kadrova, 1.03 s. `humanoid_run.pkl`: 30 fps, 0.80 s.
  - `humanoid_double_kong.pkl` sadrži torch tenzore umesto numpy-a (ne treba nam).
  - Podfolderi `long/` (11), `parc/` (181), `sie/` (51): duži i specijalni klipovi.
- `models/*.pt`: istrenirane MimicKit politike; za DeepMimic humanoid postoji samo **spinkick**
  (`deepmimic_humanoid_spinkick_model.pt`), backflip ne postoji. Ne radi bez MimicKit koda.
- `logs/deepmimic_humanoid_spinkick_log.txt`: referentna kriva učenja. Epizoda (10 s = 300 koraka)
  se popunjava oko **65M uzoraka**, plato oko 200M (4096 GPU okruženja, oko 2 h). To je okvir
  za očekivanja i za poster.
- **Nalazi iz P2 (`scripts/check_motion.py`):** `humanoid_walk.pkl` ima NaN u sva 3 dof-a vrata
  (loader ih menja nulom). Wrap klipovi se ne zatvaraju savršeno: backflip ima 6° razlike (levi
  skočni zglob), run 22° (desno rame), pa na granici ciklusa postoji mali skok poze. Najniža
  tačka reference je do −3 cm (backflip), −1.8 cm (walk) i −5.9 cm (run) ispod poda; pri RSI
  treba podići koren ako lik startuje u podu (P4).
- `.pkl` i `.pt` su pickle formati (mogu da izvrše kod pri učitavanju). Zato `.pkl` čitamo
  restriktivnim unpickler-om (dozvoljeni samo numpy tipovi), a `.pt` sa `weights_only=True`.

## Nagrada, stanje i ET: rad vs. originalni kod (provereno 25. 11.)

Izvor: `third_party/DeepMimic/DeepMimicCore` (`scenes/SceneImitate.cpp::CalcRewardImitate`,
`anim/KinTree.cpp`, `sim/CtController.cpp::BuildStatePose/BuildStateVel`, `sim/SimCharacter.cpp`)
i MimicKit `mimickit/envs/deepmimic_env.py` + `data/envs/deepmimic_humanoid_env.yaml`.

| | Rad (jedn. 5–9) | Originalni C++ (DeepMimic) | MimicKit (novi kod autora) |
|---|---|---|---|
| Članovi i težine | pose .65, vel .1, ee .15, com .1 | pose .5, vel .05, ee .15, **root .2**, com .1 | pose .5, vel .1, root_pose .15, root_vel .1, key_pos .15 |
| Skale | 2, 0.1, 40, 10 | 2, 0.1, **10**, root 5, com 10 | 0.25, 0.01, 5, 1, 10 |
| Sabiranje po zglobovima | Σ_j (sve težine 1) | Σ_j w_j uz **w normalizovane na zbir 1** (DiffWeight: root 1, chest .5, hip .5, neck/knee/shoulder .3, ankle/elbow .2, wrist 0) | težine po zglobu, bez normalizacije, bez korena |
| Koren u r_p / r_v | nejasno | rotacija korena (w=1/4.8) u r_p, ugaona brzina korena u r_v | odvojen root član |
| r_e | svetske pozicije | horizontalno relativno u odnosu na koren u **heading okviru**, visina apsolutna; ee = zglobovi zglavaka šaka i skočni zglobovi | relativno u odnosu na koren, heading okvir; + glava |
| r_c | pozicija centra mase | **brzina** centra mase: 0.1·‖Δv_c‖² | nema |
| root član | nema | ‖Δp‖² + 0.1θ² + 0.01‖Δv‖² + 0.001‖Δω‖² | sličan, dva člana |

Posledica: u radu skala 2 deluje na **zbir** grešaka 13 zglobova, a u kodu na **ponderisani prosek**
(zbir težina 1). Bukvalno prepisan rad je oko 13 puta stroži po pozi. Rezultati iz rada potiču iz koda.

**ET:** `humanoid3d.txt` ima `EnableFallContact` samo za karlicu, torzo i glavu (kao u radu), ali
`args` za backflip i walk to pregazi sa `--fall_contact_bodies 0 1 2 3 4 6 7 8 9 10 12 13 14`: pad je
kontakt tla sa **bilo kojim telom osim stopala**. Isto radi MimicKit.

**PPO u originalu** (`data/agents/ct_agent_humanoid_ppo.txt`): SGD sa momentumom (actor 2e-6, critic 5e-4),
batch 4096, minibatch 256, 1 epoha, normalizator stanja zamrznut posle 1M uzoraka, `ExpParams Rate`
1 → 0.2 tokom 64M (deo koraka sa srednjom akcijom), a u `args`: dužina epizode kao kurikulum 0.5 s → 20 s tokom 32M.

**Kurikulum dužine epizode (dodat 2. 12., `deepmimic/curriculum.py`):** `cRLSceneSimChar::UpdateTimerParams`
meša granice tajmera sa `lerp = (uzorci / anneal_samples)^4` (`cAnnealer` eTypePow, pow 4). Pošto je u args
min = max, granica je deterministička: `0.5 + 19.5·(s/32M)^4` s (16M → 1.7 s, 24M → 6.7 s, 32M → 20 s).
Okruženje dobija granicu preko `set_episode_seconds` (`AsyncVectorEnv.call`). Ishodište kurikuluma se čuva u
čekpointu; nastavak starog runa bez njega počinje kurikulum od trenutnog broja uzoraka.

**P6, eval na 33.8M (2. 12. 02:34):** NR 0.447 iz faze 0, bez pada 10 s; sa RSI pada 2/8 (~0.7 s).
Na slici: čučanj i uspravljanje prate referencu, ali **salta nema**: u fazi leta lik stoji uspravno.
Lokalni optimum „preživi umesto da rizikuješ“ (epizode 7–15 s, nagrada po koraku pala sa 0.51 na 0.42).
Na 100M isto (NR 0.541 iz faze 0, 0.442 sa RSI), salta nema. Run ostaje kao ablacija.

**Uzrok (2. 12., izolovano referentnim akcijama od čučnja, t = 0.4 s):** ograničen je bio samo kp član, a
prigušenje kd·ω (kd = 40–50 za noge) je išlo neograničeno preko modela. Pri odrazu je prigušenje trošilo
722 od 755 Nm momenta motora nogu, pa je najveća vertikalna brzina bila 0.74 m/s (referenca 2.98). Jači kp
nije pomagao (motori kuka u limitu 80–90% vremena), a kd → 0 jeste. Original (SPD) i MimicKit ograničavaju
**ukupan** moment. Popravka u `pd.py`: motor = clip(kp·e − kd·ω, ±τmax) + kd·ω (implicitno prigušenje ostaje
radi stabilnosti, eksplicitni +kd·ω ga poništava do prvog reda). Posle popravke: odraz 2.20 m/s
referentnim akcijama bez povratne sprege, ukupan moment ≤ limit, rotacija bez povratne sprege iz faze 0
−195° umesto −112°; lik i dalje stoji uz PD (nagib 2.7°), svi testovi prolaze. Run sa kurikulumom koji je
pokrenut pre popravke (0.5M uzoraka) je ugašen; novi run sa kurikulumom koristi popravljen PD.

**Run 2 (kurikulum + popravljen PD, `runs/backflip_curriculum-20261202-083415`), ugašen na 62M (2. 12. 14:25):**
NR 0.636 na 29.6M, pa zaravnjen (0.596 ± 0.092 na 59.6M; 48 RSI epizoda, 3 seed-a, 1 pad). Analiza
(`flip_diag.py`, `takeoff_diag.py`): do ~0.6 s ciklusa lik prati referencu (visina ±1 cm, ugaona brzina unazad
−260 naspram −310 °/s). Pri odrazu (0.6–0.75 s) koren dostiže 0.87 m umesto 1.05 m, rotacija unazad zamire
(−24 naspram −200 °/s), a karlica se zatim preklopi **napred** za ~100°, pa sledi doskok u čučanj. Akcije
nisu u zasićenju (0/17 zglobova nogu na |a| > 0.95), momenti su u limitu samo deo vremena (koleno 21–28%).
Iz referentnog stanja usred leta (0.82–1.10 s) politika završava rotaciju bez pada (NR 0.75–0.84), dakle
nedostaje samo odraz. Nagrada u fazi leta je 0.42, van nje 0.73, pa signal postoji.
**Nagrada je proverena red po red** prema `SceneImitate.cpp::CalcRewardImitate` (težine, skale, težine
zglobova, sastav `root_err`, `com_err`) i poklapa se, pa se ne menja. Preostala razlika je dinamika učenja:
KL po ažuriranju 0.03–0.05 i clip_frac ~0.35 su veliki (uobičajeno je KL ≈ 0.01). Hipoteza: veliki koraci
brzo zaključavaju sigurnu strategiju. → Run 3: adaptivni actor lr (D5).

**Sinhronizacija korena reference (2. 12. 15:40), nađeno preko critic loss-a:** u runu 2 critic loss je rastao
sa dužinom epizode (0.03 → 0.4–0.55), a `r_root` je padao sa 0.77 na 0.10. Original na početku svakog
ciklusa pomera horizontalnu poziciju korena referentnog lika na poziciju simuliranog lika
(`--sync_char_root_pos true`, `cSceneImitate::SyncKinCharNewCycle`; rotacija se ne sinhronizuje). Mi to
nismo radili, pa je lik za 10 s odlutao ~1 m od reference: `exp(−5·root_pos_err)` → 0.07, nestaje i član
za rotaciju korena (najjači podsticaj za salto). Pošto stanje ne sadrži apsolutnu poziciju, povrat je zavisio
od nevidljivog odstupanja, pa kritičar nije mogao da ga nauči. Popravka: `env.py` (`sync_root_pos`,
podrazumevano uključeno, `reference(t)` vraća pomerenu referencu), test `test_reference_root_syncs_on_new_cycle`.
Run 3 bez ove popravke je ugašen na 10.5M (`runs/backflip_adaptive-20261202-142722_nosync`); novi run 3
koristi i adaptivni lr i sinhronizaciju.

**Run 3 na 20.8M (2. 12. 17:30, `runs/backflip_adaptive-20261202-153144`, kurikulum ~3.4 s): pun salto.**
Ugao korena prati referencu (−360° po ciklusu, dva uzastopna salta), koren dostiže 1.19–1.26 m (ref 1.17).
NR 0.702 ± 0.028 (16 epizoda, RSI, 0/16 padova u 10 s), iz faze 0: 0.683; flip_diag 3 seed-a × 16: 0.678 ± 0.102,
1/48 pada, lik je naglavačke 270 puta (referenca 268). Za isti broj uzoraka `r_root` je 0.65 (run 2: 0.36),
KL 0.015 (run 2: 0.040), clip 0.21 (0.40). Actor lr je uglavnom na donjoj granici 1e-6, a KL je i dalje iznad
cilja 0.01 (unutar trake ×2). Slabije: `r_ee` 0.31 i `r_com` 0.43 u letu (pre ili kasnije doskok).

**Run 3 na 43.5M (19:40, kurikulum završen na 32M):** salto ostaje isti kao na 20M (ugao korena se poklapa
sa referencom). Eval na 10 s: NR 0.712 ± 0.166, 1/16 pada; flip_diag 0.683 ± 0.170, 3/48 padova (na 20M 1/48).
U letu su svi članovi malo bolji (`r_ee` 0.36, `r_root` 0.51). Na punih 20 s: 20M → 0.587 ± 0.034, 0/16;
43.5M → 0.595 ± 0.148, 1/16. NR pada sa dužinom epizode bez padova, što znači da se greška nagomilava (hipoteza:
yaw korena, koji se kao u originalu ne sinhronizuje; nije provereno). Critic loss opet raste sa dužinom epizode
(0.20 → 0.57), ali sada uz padove usred duge epizode, a `r_root` ostaje 0.56 (run 2: 0.10).

**Run 3 završen na 100M (3. 12. 01:15, 9.5 h).** Poređenje checkpointa, 20 s, RSI, 3 seed-a × 16 epizoda:

| Checkpoint | NR (20 s) | padovi | NR iz faze 0 (20 s) |
|---|---|---|---|
| 20.8M (`snap`) | 0.562 | 1/48 | 0.581 |
| 43.5M (`snap1940`) | 0.561 | 3/48 | 0.567 |
| 59.8M (`iter_014600`) | 0.732 | 3/48 | 0.729 |
| 80.3M (`iter_019600`) | 0.781 | 1/48 | 0.737 |
| **100M (`latest`, `snap_final`)** | **0.792** | 2/48 | **0.833** |

Najbolji je konačni checkpoint: 16 × 10 s daje NR 0.824 ± 0.019, 0/16 padova; flip_diag 0.790 ± 0.153, 2/48 padova,
naglavačke 265 puta (referenca 263). U letu: poza 0.89, `r_ee` 0.48, `r_root` 0.77 (na 43.5M: 0.36 / 0.51).
Pad NR-a sa dužinom epizode koji je viđen na 43.5M posle 60M nestaje. Pad sa seed-om 3 je isti start u svim
checkpointima (pad za 0.57 s): RSI start u fazi oko 0.68 s, odakle ne uspeva ni otvorena petlja referentnih akcija
(flip_diag), pa nije nestabilnost politike. Rad: backflip NR 0.729 / 72M; mi 0.79–0.82 / 100M (NR nije potpuno
uporediv: druga dužina epizode i naš sync, `docs/paper_summary.md`).

**Stanje (original):** visina korena iznad tla (1), pa za svako od 15 tela: pozicija (3) relativno u
odnosu na koren u heading okviru i rotacija u heading okviru kao **normal + tangent (6)**, a ne kao
kvaternion. Zatim linearna (3) i ugaona (3) brzina svakog tela u heading okviru, pa faza (1).
Heading je yaw x-ose korena; pri saltu je singularan (x-osa prolazi kroz vertikalu), i original živi sa tim.

## Odluke o dizajnu (za diskusiju)

| # | Pitanje | Predlog | Alternativa | Zašto |
|---|---|---|---|---|
| D0 | Izvor modela i mocap-a | ✅ **DONETO (25. 11.):** MimicKit `humanoid.xml` + MimicKit `.pkl` klipovi (`third_party/MimicKit_Data`) | sopstvena konverzija `humanoid3d.txt` i `.txt` klipova | Isti skelet, već proveren u Pengovom kodu; P1 i P2 se svode na adaptaciju umesto konverzije |
| D1 | Sferni zglob u MuJoCo-u | ✅ **DONETO (25. 11.): (a) `ball` zglob**: kd kao implicitno prigušenje zgloba, kp·log(q⁻¹q*) kao moment preko 3 motora sa ograničenjem momenta | (b) hinge trojka + `position` aktuatori | Kao rad i MimicKit/Newton; exp-map iz `.pkl`-a se direktno pretvara u kvaternion; nema gimbal lock-a. Cena: PD se računa u Python-u u svakom substep-u. |
| D2 | Akcija | 28 brojeva: exp-map cilj po sfernom zglobu (3) + ugao po kolenu/laktu (1), kao MimicKit | axis-angle (36D) kao u radu | Ista informacija, bez redundantne 4. komponente; odstupanje se upisuje u izveštaj |
| D3 | Konverzija Y-up → Z-up | uz D0 nije potrebna (MimicKit podaci su već Z-up); ako se koriste originalni `.txt`: `p → (x, −z, y)`, `q(w,x,y,z) → (w, x, −z, y)` + retargeting ramena | | |
| D4 | Backflip ciklus | ciklično kao u originalu (`wrap`): epizoda 20 s, koren se pomera za razliku između početka i kraja klipa | jedan ciklus po epizodi | Original trenira ponavljane salte |
| D5 | Optimizator | ✅ **DONETO (1. 12.):** Adam, actor 2e-5, critic 2e-4, 2 epohe, minibatch 512 (kao Isaac AMP sa fiksnom σ) | SGD kao u originalu | Adam je robusniji uz malo podešavanja; KL ≈ 0.015, clip ≈ 0.18 na početku. **Dopuna (2. 12.):** u runu 2 KL je narastao na 0.03–0.05; od runa 3 actor lr se prilagođava po minibatch-u (pravilo iz rsl_rl, KL cilj 0.01, lr u [1e-6, 1e-4]) |
| D6 | Paralelizam | `gymnasium.vector.AsyncVectorEnv`, 14–16 procesa | MJX na GPU-u | Prvo izmeriti propusnost; MJX samo ako je < 2k koraka/s |
| D8 | Varijanta nagrade | ✅ **DONETO (1. 12.): `reward: original`** u config-u; `paper` ostaje kao ablacija | samo rad | Bukvalni rad je oko 13× stroži po pozi i bez root člana; rezultati iz rada potiču iz koda |
| D9 | Tela za ET | ✅ **DONETO (1. 12.): sva tela osim stopala** (`et_exclude_bodies`) | karlica, torzo, glava | Originalni `args/train_humanoid3d_{backflip,walk}_args.txt`: `--fall_contact_bodies` = svi zglobovi osim skočnih (stopala). Raniji predlog je bio pogrešan: `EnableFallContact` iz `humanoid3d.txt` se tim argumentom pregazi |
| D7 | Redosled veština | **walk prvo** (kratko treniranje kao test celog lanca), pa backflip | odmah backflip | Ako walk ne uči, greška je u lancu, a ne u težini zadatka. Isti kod, samo drugi config. |

## Radni paketi (redom, svaki ima test koji mora da prođe)

### P1 — Model humanoida (`deepmimic/character.py` → `assets/humanoid3d.xml`)
- Parsira `humanoid3d.txt`, gradi MJCF: hijerarhija tela, geometrije (sfera/kapsula/kutija), mase, hinge trojke za sferne zglobove sa opsezima, `position` aktuatori sa kp/kd i ograničenjima momenta, pod, kontakt-parametri.
- Imena tela i zglobova ista kao u originalu, da bi mapiranje bilo trivijalno.
- **Test:** `simtool info`: masa 45 kg, visina oko 1.62 m, 28 aktuatora. `simtool scene --hold --lift 0`: lik stoji bar 2 s u nultoj pozi.

### P2 — Mocap (`deepmimic/motion.py`)
- Učitava `.txt`, konvertuje Y-up u Z-up, pretvara kvaternione zglobova u hinge uglove, računa brzine konačnim razlikama, interpolira (slerp za koren), ciklični pomeraj korena.
- Iz MuJoCo FK računa reference za nagradu: lokalne rotacije zglobova, end-effektore (2 šake, 2 stopala) i centar mase.
- Izvozi `.npz` trajektoriju za `simtool`.
- **Test:** `simtool render` walk i backflip klipova: prirodan pokret, stopala na podu, salto se vidi. Ponovno sastavljeni kvaternioni iz hinge uglova se poklapaju sa originalom (greška < 1e-6).

### P3 — Nagrada i stanje (`deepmimic/reward.py`, `deepmimic/obs.py`)
- Stanje (kao u radu): pozicije i rotacije (kvaternioni) svih tela relativno u odnosu na koren, u okviru usmerenom po pravcu korena; linearne i ugaone brzine; faza φ.
- Nagrada: 0.65 r_p + 0.1 r_v + 0.15 r_e + 0.1 r_c, sa skalama 2, 0.1, 40, 10. Članovi se vraćaju i pojedinačno, kroz `info`.
- **Test:** kad je stanje jednako referenci, svi članovi su = 1. Šum na pozi monotono smanjuje r_p.

### P4 — Okruženje (`deepmimic/env.py`)
- `reset`: RSI (φ0 ~ U[0,1)) ili fiksni početak, iz config-a.
- `step`: akcija → `ctrl`, 20 substep-ova; ET po kontaktu tela koja nisu stopala; zatim nagrada i stanje.
- **Test:** ako se kao akcija daju referentni uglovi (bez učenja), lik prati walk oko 1 s pre pada. ET radi u `scene` scenarijima. Propusnost se meri (koraka/s po procesu).

### P5 — PPO (`deepmimic/ppo.py`, `scripts/train.py`)
- Actor-critic 1024-512, fiksna σ, normalizacija observacija, GAE(λ), clip-PPO, checkpointi, tensorboard (ukupna nagrada i svaki član posebno, dužina epizode, propusnost).
- Config u YAML-u; svaki run čuva config, git hash i seed u `runs/<ime>/`.
- **Test:** rešava `Hopper-v5` (povrat > 2000 za oko 1M koraka) pre nego što se pusti na humanoida.

### P6 — Treniranje
- Walk (provera lanca) → backflip (glavni run, preko noći, u `tmux`-u).
- **Test:** walk stabilan 20 s; backflip sa NR > 0.6 i pravim saltom na videu.

### P7 — Evaluacija i materijal za poster (`scripts/eval.py`, `simtool render`)
- NR bez šuma, trajanje do pada, video sim pored reference, grafici učenja.
- Opciono: ablacija bez RSI na backflip-u, i test guranja (`simtool scene --push`).

**Velika evaluacija (3. 12., `scripts/eval_suite.py`, `scripts/plot_learning_curve.py`).**
Protokol je isti za sva tri runa: epizode od 20 s, RSI, determinisana akcija, sync korena uključen (i za runove
1–2, koji su trenirani bez njega). Run 1 je evaluiran u worktree-u koda sa starim PD-om (`e2b2981`), sa kojim je
i treniran. Uspešan salto se broji po punom ciklusu reference: koren se okrene oko svoje bočne ose za bar 80% od
okreta reference (−356°) u istom smeru, bez pada do kraja ciklusa. Intervali: bootstrap 95% za srednji NR,
Wilson 95% za udele. CSV po epizodi: `runs/<run>/eval/{final,curve}.csv` (run 1: `*_oldpd.csv`).

| Konačna politika, 5 seed-ova × 40 epizoda | NR (20 s) [95% CI] | padovi [95% CI] | uspešni salti [95% CI] | NR iz faze 0 |
|---|---|---|---|---|
| Run 3, 100M (adaptivni lr + sync) | **0.762** [0.728, 0.790] | 8.0% [5, 13] | **99.6%** [99, 100] (1933 ciklusa) | 0.833 |
| Run 2, 62M (PD popravka + kurikulum) | 0.593 [0.568, 0.614] | 7.0% [4, 11] | 0.0% (1950) | 0.640 |
| Run 1, 100M (stari PD, bez kurikuluma) | 0.348 [0.320, 0.372] | 23.0% [18, 29] | 0.0% (1637) | 0.487 |

Padovi runa 3: 12 od 16 su starti u dva uska prozora faze, i to isti prozori kao kod runa 2. To su odraz
(0.61–0.69 s, pad posle 0.57 s) i doskok (1.23–1.24 s). Iz tih stanja ne uspeva ni otvorena petlja referentnih
akcija (flip_diag), pa su to verovatno stanja iz kojih se ne može izvući, a ne nestabilnost politike. Ostala
4 pada (2%) su pravi. Bez epizoda sa padom NR je 0.826, a `r_root` 0.84.

Kriva učenja (`debug/poster/learning_curve.png`; svaki 2. checkpoint, 30 epizoda):
- Run 3 pravi prve salte na 11.5M (80%), a od 16M uspeva u ~100% ciklusa.
- Runovi 1 i 2 nemaju nijedan salto ni u jednom checkpointu.
- NR runa 3 od 25M osciluje između 0.58 i 0.79, iako je uspeh salta stalno ~100%. Oscilacije prati `r_root`
  (0.45–0.82), što je u skladu sa hipotezom o yaw-u korena koji se ne sinhronizuje (nije provereno). Zato je
  checkpoint biran po proseku, a ne po jednom eval-u.

## Podela u paru

| Osoba A — simulacija | Osoba B — učenje |
|---|---|
| P1 model, P2 mocap, P3 nagrada i stanje, P4 okruženje | P5 PPO (testira se na Hopper-u nezavisno od A), `train.py`, logovanje, P7 eval |

Spajaju se na P4 → P6, preko Gymnasium interfejsa (`deepmimic/env.py`).

**Izmena (1. 12.), zbog roka:** korisnik je izabrao „brzi režim“ (b): Claude piše `obs.py`, `env.py`,
PPO i skripte uz testove i objašnjava svaku celinu; korisnik pregleda. `reward.py` je već bio gotov.
Propusnost na Ryzen 7 7700 (8 jezgara): ~4.3k koraka okruženja/s sa 16 procesa, ~3.2k uzoraka/s sa
PPO-om, tj. ~12M/h; 70M ≈ 6 h. Ograničenje je Python režija po koraku (PD 20× po koraku), ne broj procesa.

**Odluka (25. 11.):** P3–P5 (nagradu, stanje, okruženje i PPO) pišu korisnik i partner, a
Claude je supervizor: daje specifikaciju i testove prihvatanja unapred, pregleda kod i
pomaže pri debagovanju. Razlog: RL deo je suština projekta i mora da bude njihov rad.
Redosled pisanja: `reward.py` → `obs.py` → `env.py` (paralelno, nezavisno: `ppo.py` na Hopper-u).

## Rizici

| Rizik | Rezervni plan |
|---|---|
| Euler singularitet kod ramena (D1) | `ball` zglob + PD u Python-u na 1.2 kHz |
| Lik se ne drži ni uz referentne akcije (P4) | Proveri kp/kd, trenje, kontakt-parametre (`simtool scene --hold`), substep-ove |
| PPO ne uči walk | Proveri normalizaciju, skalu akcija i σ; Stable-Baselines3 PPO kao kontrola |
| Backflip ne konvergira na vreme | Poster sa walk-om + delimičan backflip + analiza; ablacija na walk-u |
