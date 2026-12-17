# mixer-finder-worker

Тежката част на Mixer Finder: взима задачи от опашката в Postgres, обработва песните и качва резултата в R2.

## Идеята

Mixer Finder прави машъпи: една песен (основа) свири цялата, а в паузите ѝ пее гласът на друга (гост).
Приложението е разделено на три части, за да се скалира лесно:

| част | какво прави | къде върви |
|---|---|---|
| [mixer-finder-client](https://github.com/PetarPachev2105/mixer-finder-client) | React страниците: библиотека, двойки, пъзел | браузъра |
| [mixer-finder-server](https://github.com/PetarPachev2105/mixer-finder-server) | API: двойки, подреждане, рендер и мастеринг на MP3 | обикновен сървър, без видеокарта |
| [mixer-finder-worker](https://github.com/PetarPachev2105/mixer-finder-worker) | тежката работа: тегли песента, разделя глас и музика, намира такт, тон и думи, чисти гласа | машина с видеокарта или Apple чип, колкото искаш на брой |

Трите не се викат една друга. Свързват ги две общи неща:

- **Postgres** (DigitalOcean): песните (`mixer_tracks`), опашката от задачи (`mixer_jobs`) и списъкът с файловете в R2 (`mixer_files`).
  Сървърът пише задача в опашката, работникът я взима, свършва я и записва резултата.
- **Cloudflare R2** (bucket `mixer-finder`): всяка песен има папка `mixer/tracks/<id>/` със стемовете (`vocals.flac`, `inst.flac`, ...) и анализите (`meta.json`, `puzzle.json`, `wave.json`, `words.json`).
  Компютрите държат само малък кеш (`MIXER_CACHE_GB`, 2 GB по подразбиране).

```
браузър ──> client ──/api──> server ──задача──> Postgres <──взима── worker(и)
                               │                                    │
                               └──────── чете ──> R2 <── пише ──────┘
```

## Ключове (.env)

Сървърът и работникът ползват едни и същи стойности. Копирай `.env.example` като `.env` и попълни:

```
R2_ACCOUNT_ID=...          # Cloudflare R2
R2_ACCESS_KEY_ID=...
R2_SECRET_ACCESS_KEY=...
DB_HOST=...                # DigitalOcean Postgres (или DATABASE_URL=postgresql://...)
DB_PORT=25060
DB_USERNAME=doadmin
DB_PASSWORD=...
DB_DATABASE=defaultdb
DB_SSLMODE=require
```

`.env` никога не влиза в git.

## Сетъп (веднъж на нова машина)

```bash
git clone git@github.com:PetarPachev2105/mixer-finder-worker.git
cd mixer-finder-worker
./setup.sh
```

`setup.sh` слага ffmpeg и Python 3.10+ (през brew на Mac, apt на Linux; вграденият 3.9 на Mac не става), прави `.venv`, инсталира torch
(CUDA при NVIDIA, CPU на Linux без видеокарта, нормалния с Apple MPS на Mac), пакетите и тегли всички модели:
Demucs, faster-whisper, BS-RoFormer, Mel-RoFormer karaoke и DeEcho-DeReverb. Накрая прави `.env`, ако го няма.

## Пускане

```bash
./run.sh                       # работи, докато не го спреш
./run.sh --once                # докато опашката се изпразни
./run.sh --kinds=analyze,words # само тези задачи
caffeinate -dims ./run.sh      # на Mac: да не заспива
```

**На една машина пускай един терминал.** Работникът сам върши две песни едновременно: видеокартата разделя
следващата песен, докато процесорът анализира и слуша думите на текущата. Два терминала на Мака правеха общо
около 16-17 песни на час, а един сам около 19, защото си пречеха. `PIPELINE=0` го изключва (по подразбиране е
включено при видеокарта или Apple чип и изключено само на процесор).

Спиране:
- **Ctrl+C веднъж**: довършва песните, които обработва (до две), и спира.
- **Ctrl+C втори път**: спира веднага, а задачите се връщат в опашката.
- **`./stop.sh`**: всички работници от тази папка довършват песните си и спират.

Може да пуснеш работници на различни машини (лаптоп, MacBook, GPU в DigitalOcean).
Никога двама не взимат една и съща задача. `DEVICE=auto` избира CUDA, после Apple MPS, после процесора.

## Когато YouTube блокира

След много песни подред YouTube понякога спира машината с „Sign in to confirm you're not a bot“. Видеата са наред,
затова работникът не ги проваля: връща задачата в опашката и не тегли от YouTube 10 минути (после 20, 40, до 2 часа),
а междувременно върши другите задачи. В лога пише `YouTube blocks this machine`.

Ако блокът не минава, дай на yt-dlp бисквитките от браузър, в който си влязъл в YouTube (в `.env`):

```
YTDLP_COOKIES_FROM_BROWSER=chrome     # или safari, firefox
# или YTDLP_COOKIES=/път/до/cookies.txt
```

Задачи, провалени от стария работник с „частно или иска вход“, се връщат така (веднъж на линк):

```bash
.venv/bin/python tools/retry.py        # само показва
.venv/bin/python tools/retry.py --go   # връща ги в опашката
```

## Задачите

| задача | какво прави |
|---|---|
| `analyze` | YouTube линк, име или качен файл: стемове, такт, тон, карта на гласа, вълни, думи |
| `words` | думите с времена (`words.json`) |
| `roformer` | по-чистият глас на цялата песен (`vocals_rf.flac`) |
| `clean` | изчистени парчета глас за пъзела (`clean/*.wav`) |
| `reanalyze` | анализът наново от стемовете (след промяна в анализа) |

## Приоритет

Работникът взима първо задачата с най-висок `priority`:
- **10**: всичко, което приложението пуска, защото някой чака.
- **0**: масовата работа от `tools/`.

Спешна задача минава следваща, щом някой работник довърши текущата си песен. Не е нужно никого да спираш.

```bash
.venv/bin/python tools/priority.py 123            # задача 123 следваща (priority 100)
.venv/bin/python tools/priority.py <id на песен>  # всички чакащи задачи на песента
.venv/bin/python tools/enqueue.py --priority=50 "линк"
```

## Инструменти

- `tools/enqueue.py "линк или име" ...` или `--file links.txt`: слага песни в опашката
- `tools/enqueue.py --held`: задържаните песни наново
- `tools/library.py`: списък с топ хитовете (БГ и световни) като YouTube линкове
- `tools/models.py`: тегли моделите (setup.sh го пуска)
- `tools/import_old.py`: еднократно, песните от старото приложение в базата
