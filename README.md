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
2. Buka **Settings → Pages**, pilih branch `main` dan folder `/ (root)`, lalu **Save**.
3. Setelah beberapa menit, game bisa dibuka di `https://<username>.github.io/<nama-repo>/`.

## Cara bermain

1. **Atur permainan:** isi nama pemain (1 sampai 8), pilih batas waktu, dan pilih tema (Buah, Hewan, Makanan, Kendaraan, Alam, Benda, atau Acak).
2. **Giliran pemain:** layar "Giliran" muncul sebelum tiap pemain. Oper perangkat ke pemain tersebut, lalu tekan **Mulai menggambar**.
3. **Menggambar:** kata yang harus digambar tampil di pojok kanvas. Counter time menghitung mundur dan gambar dikirim otomatis saat waktu habis. Gambar juga bisa dikirim lebih awal dengan **SUBMIT**.
4. **Hasil:** semua gambar ditampilkan. Pemain menilai bersama dengan bintang 1 sampai 5, lalu muncul pemenang dan peringkat.

Pilihan **Tanpa batas** mengubah counter menjadi stopwatch yang menghitung naik. Pemain menekan SUBMIT sendiri saat selesai. Waktu tiap pemain ditampilkan di halaman hasil.

## Fitur

- Kanvas dengan warna latar yang bisa diganti
- Undo dan redo (sampai 20 langkah), tombol clear untuk mengosongkan kanvas, dan tombol rotate untuk memutar gambar 90° searah jarum jam
- Counter time format `menit : detik : 1/60 detik`
- Mendukung layar sentuh dan mouse
- Tampilan menyesuaikan layar HP

## Alat gambar

| Alat | Keterangan |
|---|---|
| Pensil | Acuan ukuran dan opacity (1×, 100%) |
| Spidol | Ukuran 2× pensil, opacity 70% × opacity slider |
| Kuas | Ukuran 3× pensil, opacity 40% × opacity slider |
| Spray cat | Titik-titik acak di sekitar kursor |
| Ember cat | Mengisi area tertutup dengan warna |
| Penghapus | Menghapus gambar, mengikuti pilihan lingkaran |
| Pipet | Mengambil warna dari kanvas |
| Bentuk | Kotak, lingkaran, segitiga, bintang, garis, segi lima, belah ketupat, dan hati |

### Enam pilihan lingkaran (ujung kuas)

Pilihan ini berlaku untuk pensil, spidol, kuas, spray, ember cat, penghapus, dan bentuk.

| Lingkaran | Hasil |
|---|---|
| Kiri atas | Solid, tidak terpengaruh opacity |
| Tengah atas | Alpha rata, mengikuti opacity |
| Kanan atas | Hanya tepian, solid |
| Kiri bawah | Tepi solid, makin ke tengah makin transparan sesuai opacity |
| Tengah bawah | Tengah solid, makin ke tepi makin transparan sesuai opacity |
| Kanan bawah | Hanya tepian, alpha mengikuti opacity |

Faktor alat (spidol 70%, kuas 40%) dikalikan ke bagian solid maupun bagian opacity. Contoh dengan opacity slider 80%:

| | Pensil | Spidol | Kuas |
|---|---|---|---|
| Lingkaran solid | 100% | 70% | 40% |
| Lingkaran opacity | 80% | 56% | 32% |

### Slider

- **Segitiga:** lebar goresan pensil sama dengan lebar segitiga di posisi slider. Spidol 2× dan kuas 3× dari lebar itu.
- **Terang-gelap:** atas hampir putih, tengah warna dari color wheel, bawah hampir hitam.
- **Opacity:** atas 0% (transparan penuh), bawah 100% (warna penuh).
- **Kotak kiri bawah:** warna latar. Ketuk untuk mengisi latar dengan warna aktif.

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
- [ ] Lebih banyak tema dan kata
- [ ] Dibungkus sebagai aplikasi Android (Capacitor atau TWA)

## Lisensi

Tambahkan lisensi sesuai keinginanmu, misalnya [MIT](https://choosealicense.com/licenses/mit/).
