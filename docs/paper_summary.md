# DeepMimic — sažetak rada

Peng, Abbeel, Levine, van de Panne. *DeepMimic: Example-Guided Deep Reinforcement Learning
of Physics-Based Character Skills.* ACM TOG 37(4), SIGGRAPH 2018. arXiv:1804.02717

## Problem

Kako naučiti fizički simuliran lik (humanoid) da izvodi prirodne i dinamične pokrete
(hod, trčanje, salto, spin-kick) tako da i dalje reaguje na poremećaje i ispunjava zadatke?

- Kinematska animacija (puštanje mocap-a) izgleda prirodno, ali ne reaguje na fiziku.
- „Čist“ RL sa ručno pisanom nagradom (npr. „idi napred“) daje funkcionalne, ali
  neprirodne pokrete: trzanje, asimetrija, čudni položaji ruku.

**Ideja:** RL nagrada se sastoji od člana za **imitaciju referentnog mocap klipa** i,
po potrebi, člana za **zadatak**. Politika uči koje momente da primeni da bi fizički lik
pratio klip.

## Formulacija

**Stanje s** (197 dimenzija za humanoid): pozicije svih linkova relativno u odnosu na
koren (karlicu), rotacije linkova kao kvaternioni, linearne i ugaone brzine linkova.
Sve je izraženo u lokalnom koordinatnom sistemu korena, sa x-osom duž pravca u kom lik
gleda. Dodaje se i **faza φ ∈ [0,1]**, koja govori gde je lik u klipu.

**Akcija a** (36 dimenzija): ciljne orijentacije za **PD kontrolere** u svakom zglobu.
Za sferne zglobove (3 stepena slobode) to je axis-angle (4 broja), a za kolena i laktove
jedan ugao. PD kontroleri su *stable PD* (Tan i saradnici, 2011). Politika radi na
**30 Hz**, a fizika (Bullet) na **1.2 kHz**.

**Politika:** π(a|s) = N(μ(s), Σ), gde je Σ fiksna dijagonalna kovarijansa
(hiperparametar). μ(s) je MLP 1024 → 512 sa ReLU i linearnim izlazom. Value mreža ima
istu arhitekturu i jedan linearan izlaz.

**Nagrada:**

```
r   = w_I · r_I + w_G · r_G            w_I = 0.7, w_G = 0.3  (samo imitacija: r = r_I)
r_I = 0.65·r_p + 0.10·r_v + 0.15·r_e + 0.10·r_c

r_p = exp(-2   · Σ_j ||q̂_j ⊖ q_j||²)      poza: ugao razlike kvaterniona po zglobu
r_v = exp(-0.1 · Σ_j ||q̂̇_j − q̇_j||²)      ugaone brzine zglobova (referentne konačnim razlikama)
r_e = exp(-40  · Σ_e ||p̂_e − p_e||²)      end-effectori: 2 šake i 2 stopala, svetske koordinate [m]
r_c = exp(-10  · ||p̂_c − p_c||²)          centar mase
```

**Učenje:** PPO sa clip objektivom. Value funkcija se uči preko TD(λ), a prednosti
(advantages) se računaju preko GAE(λ). Epizoda traje najviše 20 s za ciklične veštine,
odnosno jedan ciklus za aciklične. Hiperparametri su u dodatnom materijalu; vrednosti iz
originalnog repoa su γ = 0.95, λ = 0.95, clip 0.2 (*treba proveriti u `args/` fajlovima
repoa*).

## Dva ključna doprinosa za treniranje

1. **Reference State Initialization (RSI):** početno stanje epizode uzima se iz
   *nasumičnog trenutka* referentnog klipa (poza i brzine), a ne uvek sa početka.
   Agent odmah vidi „dobra“ stanja iz kasnijih faza pokreta (npr. vrh salta), pa ne
   mora sekvencijalno da otkrije ceo pokret.
2. **Early Termination (ET):** epizoda se prekida kada torzo ili glava dodirnu tlo, i od
   tog trenutka nagrada je 0. Tako podaci nisu pretrpani bezvrednim stanjima ležanja na
   podu, a pad je implicitno kažnjen.

## Rezultati

- Humanoid: 13 linkova, 45 kg, 1.62 m, 34 stepena slobode (28 aktuiranih).
- Oko 25 veština naučeno je istom metodom i istim hiperparametrima.
  Normalizovani povrat (NR) i broj uzoraka:
  walk 0.985 / 61M, run 0.951 / 53M, spinkick 0.748 / 67M, backflip 0.729 / 72M.
- **Ablacija (Tabela 5, Slika 11):**

  | Veština  | RSI + ET | samo ET | samo RSI |
  |----------|----------|---------|----------|
  | Backflip | 0.791    | 0.730   | 0.379    |
  | Sideflip | 0.823    | 0.717   | 0.355    |
  | Spinkick | 0.848    | 0.858   | 0.358    |
  | Walk     | 0.980    | 0.981   | 0.974    |

  - Bez ET povrat je mnogo manji kod svih dinamičnih veština.
  - Bez RSI je povrat kod backflip-a sličan, ali **kvalitativno neuspešan**: lik nikad ne
    napravi pun salto, nego samo mali skok unazad. Zaključak: **sam povrat nije dovoljna
    metrika**, potreban je i video ili kvalitativna analiza.
  - Za hod RSI i ET skoro da nisu bitni.
- **Robusnost (Tabela 6):** maksimalno guranje karlice tokom 0.2 s koje lik izdrži
  (walk 240 N napred / 300 N u stranu; run 720/300; spinkick 690/600), iako tokom
  treniranja nije bilo nikakvih poremećaja.
- **Proširenja:** zadaci (target heading, strike, throw, teren sa heightmap-om),
  multi-clip nagrada (max po klipovima), skill selector (one-hot cilj), kompozitna
  politika (Boltzmann preko value funkcija), retargeting na Atlas i na mesečevu gravitaciju.

## Ograničenja (iz rada)

- Faza je vezana za vreme, pa politika ne može da menja tempo pokreta.
- PD pojačanja se podešavaju ručno za svaki lik.
- Treniranje je sporo (oko 60M uzoraka po veštini), i svaka veština zahteva svoju politiku.
- Nagrada je ručno definisana metrika sličnosti, sa ručnim težinama.

## Šta naša reimplementacija menja (navesti u izveštaju)

| Original | Mi | Razlog |
|---|---|---|
| Bullet, 1.2 kHz u radu (600 Hz u javnom `args` fajlu za backflip) | MuJoCo, 600 Hz | Prati javni config; MuJoCo je moderan i brz simulator |
| Sferni zglob + axis-angle akcija (36D) | `ball` zglob + exp-map akcija (3 po sfernom zglobu, ukupno 28D) | Ista informacija bez redundantne komponente; isto kao MimicKit |
| Stable PD (Tan 2011), ukupan moment ograničen | kd kao prigušenje zgloba (implicitno, `implicitfast`); motor = clip(kp·log(q⁻¹q*) − kd·ω, ±τmax) + kd·ω, pa je ukupan moment ograničen kao u originalu | Implicitni član prigušenja daje stabilnost kao SPD. Do 2. 12. je bio ograničen samo kp član: neograničeno prigušenje je pri odrazu poništavalo motore (0.74 umesto ~3 m/s), pa salto nije bio fizički izvodljiv (`docs/plan.md`, P6) |
| Skelet iz `humanoid3d.txt`, 45 kg | MimicKit `humanoid.xml` (isti skelet, mase iz gustine), **50.05 kg**, 1.61 m | Gotov MJCF od autora (D0) |
| Opsezi sfernih zglobova | `ball` zglobovi bez ograničenja opsega (kolena i laktovi zadržavaju opseg) | MuJoCo `ball` ima samo konusni limit; za imitaciju nije kritično |
| Kontakt: Bullet | MuJoCo, pod `condim=3`, trenje 1.0 | |
| Brzine reference iz konačnih razlika | Brzina reference = tačan izvod interpolirane putanje (konstantna po intervalu kadrova, `mj_differentiatePos`) | qpos i qvel reference su međusobno konzistentni (bitno za RSI); centralne razlike pri 16 fps su odstupale i do 50% |
| TensorFlow 1, MPI | PyTorch, vektorizovana okruženja | |
| Nagrada iz rada (jedn. 5–9) | Nagrada iz originalnog koda (`SceneImitate.cpp`): ponderisani zglobovi, root član, brzina centra mase, end-effektori u heading okviru (`reward: original`) | Kod je dao rezultate iz rada; formule iz rada su oko 13× strože po pozi (`docs/plan.md`, D8) |
| ET: torzo ili glava (tekst rada) | Kontakt tla sa bilo kojim telom osim stopala, provera na 120 Hz | Kao originalni `args` za backflip i walk (D9) |
| SGD + momentum, 1 epoha, minibatch 256 | Adam (2e-5 / 2e-4), 2 epohe, minibatch 512 | D5 |
| Referenca se na početku ciklusa horizontalno pomera na lik (`--sync_char_root_pos true`) | Runovi 1–2 i prvi run 3: bez sinhronizacije (lik odluta ~1 m za 10 s, `r_root` → 0). Od 2. 12. 15:40 kao original | Propust, popravljen; runovi 1–2 su trenirani bez njega |
| Fiksan actor lr (2e-6, SGD) | Od runa 3: adaptivni actor lr po KL-u (cilj 0.01, ×/÷1.5 po minibatch-u, rsl_rl) | Sa fiksnim lr-om KL je bio 0.03–0.05 i politika se zaglavila u skoku bez rotacije (D5, `docs/plan.md` P6) |
| `ExpParams Rate` 1 → 0.2 (deo koraka bez šuma) | Uvek stohastička akcija | Jednostavnije; σ = 0.05 je ionako mala |
| Kurikulum dužine epizode 0.5 s → 20 s (32M uzoraka) | Prvi run: fiksno 20 s; `configs/backflip_curriculum.yaml`: kao original | Prvi run bez kurikuluma je na 33M naučio da preskoči salto (vidi `docs/plan.md`, P6); kurikulum je dodat 2. 12. |
| NR u radu (backflip 0.729; protokol evaluacije nije detaljno opisan) | NR determinisane politike, epizode od 20 s, RSI, 200 epizoda (5 seed-ova), bootstrap 95% CI; uz to i udeo uspešnih salta po ciklusu | Brojke nisu potpuno uporedive sa radom; zato prijavljujemo i uspeh salta, jer rad kaže da sam povrat nije dovoljan (ablacija bez RSI) |
| Akcija u granicama zglobova | Normalizovana akcija ∈ [−1, 1], cilj = sredina + polu-opseg·a (opsezi hinge-ova iz MimicKit modela), kvadratna kazna za srednju vrednost van [−1, 1] | Kao MimicKit (`action_bound_weight`) |
