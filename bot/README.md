# speeddraw-bot

Pustaka Python yang **memainkan game Speed Draw sungguhan** (lewat Playwright) pada 4 level:
**cupu, biasa, hebat, jenius**. Bot memakai pena bertekanan, 8 tool (pencil, pen, crayon, eraser, brush,
bucket, spray, blur), roda warna + slider terang/gelap/opasitas/ukuran, swatch latar, dan membaca kembali
kanvas untuk koreksi (level jenius).

## Pasang
    pip install -e .
    playwright install chromium

## Pakai
    speeddraw-bot play --url https://lufiaysidalim.github.io/speeddraw/ \
        --players "Budi=cupu,Sari=biasa,Dewi=hebat,Raka=jenius" --time 60 [--headed] [--shots folder]
    speeddraw-bot preview --word jeruk --level jenius --out jeruk.png   # tanpa browser
    speeddraw-bot icons                                                 # daftar ikon acuan

Python:

    from speeddraw_bot import play_match
    play_match("file:///path/index.html", {"Budi": "jenius"}, time_s=60)

## Level
- cupu: sedikit warna, krayon tebal, goresan goyang, banyak bagian terlewat.
- biasa: kontur pen + isian krayon/kuas, 8–10 warna.
- hebat: kuas isi, kontur, bayangan/sorot, pencil detail, blur.
- jenius: semua tool, bucket, spray/blur, bayangan-sorot, detail, lalu koreksi dari hasil kanvas.

Waktu menggambar dijaga ≈ ≤30% batas waktu giliran. "Sempurna" bersifat pendekatan: acuan berupa ikon SVG
bawaan (offline) atau gambar dari internet untuk kata kustom.
