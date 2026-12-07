# Speed Draw

Game menggambar cepat berbasis web. Pemain mendapat tema dan kata, lalu menggambarnya sebelum waktu habis. Mainnya bergiliran di satu perangkat, dan hasilnya dinilai bersama-sama.

Seluruh game ada di satu file `index.html`, tanpa library, tanpa build, dan tanpa koneksi internet.

> Proyek ini terinspirasi dari konsep umum game "menggambar sesuai tema dengan batas waktu". Ini bukan produk resmi dari game mana pun dan tidak memakai aset dari game lain.

## Cara menjalankan

**Langsung di perangkat**
1. Unduh `index.html`.
2. Buka file tersebut di browser (Chrome, Safari, Firefox, dan sebagainya).

**Lewat GitHub Pages**
1. Upload `index.html` ke root repository.
2. Buka **Settings → Pages**, pilih **Deploy from a branch**, branch `main` dan folder `/ (root)`, lalu **Save**.
3. Setelah beberapa menit, game bisa dibuka di `https://<username>.github.io/<nama-repo>/`.

## Cara bermain

1. **Atur permainan:** isi nama pemain (1 sampai 8), pilih batas waktu (1 menit, 5 menit, 10 menit, tanpa batas, atau custom), dan pilih tema (Buah, Hewan, Makanan, Kendaraan, Alam, Benda, atau Acak).
2. **Giliran pemain:** layar "Giliran" muncul sebelum tiap pemain. Oper perangkat ke pemain tersebut, lalu tekan **Mulai menggambar**.
3. **Menggambar:** nama barang yang harus digambar tampil di tab kuning di tengah header. Counter time menghitung mundur dan gambar dikirim otomatis saat waktu habis. Gambar juga bisa dikirim lebih awal dengan **SUBMIT**.
4. **Hasil:** semua gambar ditampilkan. Pemain menilai bersama dengan bintang 1 sampai 5, lalu muncul pemenang dan peringkat.

Pilihan **Tanpa batas** mengubah counter menjadi stopwatch yang menghitung naik. Pemain menekan SUBMIT sendiri saat selesai. Waktu tiap pemain ditampilkan di halaman hasil.

## Alat gambar

Ukuran dan opacity semua alat mengacu ke **pensil**.

| Alat | Ukuran | Opacity | Karakter |
|---|---|---|---|
| Pensil | 1× | 100% | Tepi tajam. Tekanan stylus sangat berpengaruh pada ukuran. |
| Spidol | 2× | 70% | Tepi rata. Tekanan sedikit mengubah ukuran. |
| Crayon | 2,5× | 85% | Tekstur berbutir seperti kertas, tepi kasar. Tekanan mengatur kepadatan butir. |
| Kuas (cat air) | 3× | 40% | Tembus pandang, tepi lebih pekat (wet edge), variasi halus. Tekanan mengatur ukuran dan opacity. |
| Penghapus | 2× | 100% | Mengikuti pilihan ujung kuas. |
| Ember cat | - | - | Mengisi area tertutup, mengikuti pilihan ujung kuas. |
| Spray cat | 3× | 100% | Titik-titik acak di sekitar kursor. |
| Blur (spons) | 2× | 100% | Mengaburkan gambar, kekuatannya mengikuti pilihan ujung kuas. |
| Pipet | - | - | Mengambil warna dari kanvas. |
| Bentuk | - | - | Kotak, lingkaran, segitiga, bintang, garis, segi lima, belah ketupat, dan hati. |

Faktor ukuran dan opacity dikalikan dengan slider. Contoh dengan opacity slider 80%: pensil 80%, spidol 56%, kuas 32%.

### Delapan pilihan ujung kuas (lingkaran)

Pilihan ini berlaku untuk pensil, spidol, crayon, kuas, spray, ember cat, penghapus, blur, dan bentuk.

| Lingkaran | Hasil |
|---|---|
| Solid | Solid, tidak terpengaruh opacity |
| Transparan rata | Alpha rata, mengikuti opacity |
| Solid ke transparan (gradasi diagonal) | Awal goresan solid, akhir goresan mengikuti opacity |
| Hanya tepi (solid) | Hanya tepian, solid |
| Tepi solid, tengah transparan | Tepi solid, makin ke tengah makin transparan sesuai opacity |
| Tengah solid, tepi transparan | Tengah solid, makin ke tepi makin transparan sesuai opacity |
| Transparan ke solid (gradasi diagonal) | Awal goresan mengikuti opacity, akhir goresan solid |
| Hanya tepi (transparan) | Hanya tepian, alpha mengikuti opacity |

Pada goresan, gradasi awal-akhir berjalan sepanjang sekitar 360 piksel kanvas. Pada ember cat dan bentuk, gradasinya berjalan diagonal dari kiri atas ke kanan bawah (ember cat) atau searah drag (bentuk). Garis lurus selalu tetap berbentuk garis penuh.

### Slider

- **Segitiga:** lebar goresan pensil sama dengan lebar segitiga di posisi slider.
- **Terang-gelap:** atas hampir putih, tengah warna dari color wheel, bawah hampir hitam.
- **Opacity:** atas 0% (transparan penuh), bawah 100% (warna penuh).
- **Kotak kiri bawah:** warna latar. Ketuk untuk mengisi latar dengan warna aktif.

## Fitur lain

- **Stabilizer** (tombol di pojok kiri bawah kanvas): level 0 sampai 3. Makin tinggi, goresan makin halus.
- **Zoom dan geser:** cubit dua jari untuk memperbesar (sampai 600%), geser dengan dua jari. Di komputer gunakan scroll mouse. Tombol persentase mengembalikan ke 100%. Jika jari kedua menyentuh saat menggambar, goresan itu dibatalkan.
- **Sensitivitas tekanan:** aktif untuk stylus (misalnya S Pen) dan bisa dimatikan dengan tombol "Tekanan".
- **Palet warna:** 14 slot yang terisi otomatis dengan warna yang baru dipakai. Ketuk warna untuk memakainya. Ketuk slot kosong untuk menyimpan warna aktif.
- **Undo dan redo** (sampai 20 langkah), **clear** untuk mengosongkan kanvas, dan **rotate** untuk memutar gambar 90° searah jarum jam.
- Mendukung layar sentuh dan mouse, dan tampilan menyesuaikan layar HP.

## Struktur proyek

```
.
├── index.html   # seluruh game (HTML, CSS, dan JavaScript)
└── README.md
```

## Teknologi

- HTML5 Canvas
- JavaScript murni (vanilla), tanpa framework
- CSS murni

## Rencana pengembangan

- [ ] Mode online multipemain (room dengan kode, penilaian atau tebak-tebakan antarpemain)
- [ ] Simpan gambar ke galeri
- [ ] Layer, lasso, dan smudge
- [ ] Lebih banyak tema dan kata
- [ ] Dibungkus sebagai aplikasi Android (Capacitor atau TWA)

## Lisensi

Tambahkan lisensi sesuai keinginanmu, misalnya [MIT](https://choosealicense.com/licenses/mit/).

## Lawan komputer (AI)

Di layar awal, setiap pemain punya pilihan **Manusia / AI Cupu / AI Biasa / AI Hebat / AI Jenius** (di sebelah kiri tombol ×).

- AI mencari **gambar acuan di internet** dari nama bendanya (Wikimedia Commons, lalu gambar artikel Wikipedia). Game perlu terhubung ke internet agar ini bekerja. Tanpa internet, AI tetap menggambar bentuk karangan sederhana.
- Gambar acuan dianalisis (siluet dan warna), lalu AI menggambar ulang dengan **tool, warna, ukuran, dan opacity yang sama dengan pemain** dan terlihat langsung di layar.
- Semakin tinggi levelnya, semakin rapi: cupu miring dan warnanya salah, jenius memakai latar, beberapa kuas, blur, sorotan, dan garis tepi.
- AI selesai paling lama **30% dari batas waktu** (tanpa batas: 12 s sampai 55 s sesuai level). Tombol **LEWATI** menyelesaikan gambar AI seketika.

## Suara dan getar

Suara dibuat langsung oleh browser (tanpa file audio): klik, hitung mundur 10 detik terakhir, waktu habis, submit, bintang, dan pemenang. Getar memakai `navigator.vibrate` (Android Chrome). Keduanya bisa dimatikan di layar awal dan pengaturannya tersimpan.

## Kosa kata

13 tema dan sekitar 490 kata: Buah, Sayuran, Hewan, Makanan, Kendaraan, Alam, Benda, Profesi, Fantasi, Olahraga, Tempat, Pakaian, Musik. Setiap kata punya nama Inggris untuk pencarian gambar acuan (di dalam `RAW` pada `index.html`).


## AI mencari "icon" di internet

Saat AI mendapat soal, ia mencari gambar dengan kata kunci **icon colour + nama benda** (misal `icon colour orange`) di Wikimedia Commons, lalu Openverse dan Wikipedia sebagai cadangan. Gambar yang ditemukan dijadikan acuan menggambar. Selama memakai AI, game harus terhubung internet. Tanpa internet, AI menggambar karangan sendiri.

Semakin tinggi level, semakin banyak tool yang dipakai:

- **Cupu**: crayon saja, warna dan posisi meleset, garis putus-putus, kadang salah menghapus.
- **Biasa**: spidol, crayon, penghapus untuk merapikan tepi, garis tepi spidol.
- **Hebat**: kuas semi-transparan, spidol, crayon, bayangan, pensil untuk detail, sponge blur, warna latar.
- **Jenius**: semua tool, kuas gradasi untuk cahaya dan bayangan, bayangan tanah, tebal-tipis garis dengan tekanan, penghapus untuk sorotan, spray, dan latar dengan ember gradasi.

Total waktu gambar AI maksimal 30% dari batas waktu. Tombol LEWATI melompati animasinya.


## Database icon SVG (offline)

Semua 488 kata soal punya icon SVG buatan skrip yang tersimpan di dalam `index.html` (objek `IC`). Saat AI mendapat soal, icon itu dijadikan acuan menggambar, jadi AI bisa menggambar tanpa internet. Hanya untuk kata buatan sendiri (kolom "kata sendiri"), AI mencari `icon colour <nama benda>` di internet. Jika tidak ketemu, AI menggambar karangan sendiri.


## Pembaruan: tombol LEWATI & alat AI
- Tombol **LEWATI** pada giliran AI tidak lagi membuat game hang. Sisa gambar diselesaikan bertahap (potongan ~10 ms per frame),
  gambar disimpan per area yang berubah saja, dan bayangan blur dipakai ulang.
- Semua level AI sekarang memakai banyak alat: pensil, spidol (pen), krayon, kuas, spray, penghapus, ember (bucket) dan blur
  (blur untuk Hebat dan Jenius).
- Tiap giliran baru: slider di tengah, roda warna di pusat, palet kosong, alat pensil, ujung solid.
