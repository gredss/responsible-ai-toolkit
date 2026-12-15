"""
Teks panduan berbahasa Indonesia untuk dashboard Streamlit (tanpa import Streamlit / torch).

Setiap pernyataan di sini menggambarkan sesuatu yang memang ada di kode atau hasil yang
tersimpan: dataset (dataset/Dataset-description.md), 5 model spesialis per domain, tiga
varian IndoBERT (config.py), perturbasi sinonim pada 10 / 20 / 30 % kata dengan batas cosine
IndoBERT [0.80, 0.95] (perturbation_engine.py), dan dua basis evaluasi (set uji penuh vs
subset sepadan, evaluation_engine.summarize_model_results).
"""

from typing import Dict, List, Tuple

APP_TITLE = "Deteksi clickbait berbahasa Indonesia: seberapa andal?"
APP_SUBTITLE = (
    "Laporan interaktif tentang seberapa baik model IndoBERT mengenali judul clickbait, "
    "dan seberapa besar kinerjanya berubah saat topik berita berganti atau kata-kata diganti sinonim."
)

# ─────────────────────────────────────────────────────────────────────────────
# NAMA TAB (bahasa sehari-hari dulu, pertanyaan penelitian menyusul)
# ─────────────────────────────────────────────────────────────────────────────

TAB_START = "Mulai di sini"
TAB_OVERVIEW = "1. Akurasi keseluruhan"
TAB_SHIFT = "2. Topik baru"
TAB_PERTURB = "3. Judul dengan kata diganti"
TAB_BAYES = "4. Bukti statistik"
TAB_LIVE = "5. Coba judul sendiri"
TAB_SUMMARY = "6. Ringkasan & unduhan"

TABS: List[str] = [TAB_START, TAB_OVERVIEW, TAB_SHIFT, TAB_PERTURB, TAB_BAYES, TAB_LIVE, TAB_SUMMARY]

# (tab, pertanyaan yang dijawab, yang bisa dilakukan, perlu persiapan tambahan?)
TAB_GUIDE: List[Tuple[str, str, str, str]] = [
    (TAB_OVERVIEW, "Seberapa baik tiap model pada topik yang dipelajarinya, dan pada topik yang belum dipelajari? (RQ2)",
     "Bandingkan skor in-domain dan cross-domain untuk ketiga model.", "Tidak"),
    (TAB_SHIFT, "Perpindahan dari topik mana ke topik mana yang paling menurunkan kinerja? (RQ1)",
     "Baca heatmap 5x5 serta tabel Source Drop dan Target Drop.", "Tidak"),
    (TAB_PERTURB, "Apakah mengganti kata dengan sinonim (10 / 20 / 30 %) merugikan model? (RQ3)",
     "Lihat bagaimana skor bergerak dari Clean ke Low, Medium, dan High, serta berapa prediksi yang berubah.", "Tidak"),
    (TAB_BAYES, "Apakah perbedaan yang terlihat nyata, atau hanya kebetulan?",
     "Baca credible interval untuk setiap perbandingan dalam penelitian ini.", "Tidak"),
    (TAB_LIVE, "Apa kata model terlatih tentang judul yang saya tulis sendiri? (RQ4)",
     "Ketik sebuah judul, ubah kata-katanya bila mau, lalu lihat kedua prediksinya.", "Ya: mesin inferensi (atau torch + checkpoint model bila dijalankan sendiri)"),
    (TAB_SUMMARY, "Apa temuan utamanya, dalam bahasa yang mudah dipahami?",
     "Baca temuan dan keterbatasan penelitian, lalu unduh bila perlu.", "Tidak"),
]

# ─────────────────────────────────────────────────────────────────────────────
# MULAI DI SINI
# ─────────────────────────────────────────────────────────────────────────────

WHAT_IS_THIS = """
**Apa ini?** Dashboard untuk tesis tentang **deteksi clickbait pada judul berita berbahasa Indonesia**.
Di sini Anda bisa menelusuri hasil tiga model IndoBERT (**base**, **large**, dan **lite**) yang
mengklasifikasikan sebuah judul sebagai *clickbait* atau *non-clickbait*.

**Masalah apa yang dibahas?** Detektor clickbait yang skornya bagus pada topik yang dipakai saat
pelatihan belum tentu tetap andal di dunia nyata, ketika judul datang dari topik lain dan dengan
pilihan kata yang berbeda. Dashboard ini mengukur dua hal:

1. **Pergeseran topik**: apa yang terjadi saat model yang dilatih pada satu topik berita diuji pada topik lain.
2. **Perubahan kata**: apa yang terjadi saat kata-kata dalam judul diganti dengan sinonimnya.
"""

DATA_AND_MODELS = """
- **Data:** 5000 judul berita berbahasa Indonesia dari CNN Indonesia, Kompas, Detik, Tempo, dan Tribun News,
  masing-masing 1000 judul untuk lima topik (disebut *domain*): **Technology, Politics, Health, Sport, Education**
  (Teknologi, Politik, Kesehatan, Olahraga, Pendidikan). Tiga anotator memberi label *clickbait* atau
  *non-clickbait* pada setiap judul (Fleiss' kappa 0.72).
- **Model:** tiga varian IndoBERT: **base**, **large**, dan **lite**. Untuk tiap varian dilatih lima
  *spesialis*, satu per domain, jadi setiap model punya 5 spesialis.
- **Set uji:** 15% dari tiap domain, yaitu 150 judul per domain (750 judul seluruhnya). Setiap spesialis
  diuji pada set uji domainnya sendiri dan pada set uji keempat domain lainnya.
"""

STEPS: List[Tuple[str, str]] = [
    ("Pilih model di sidebar (boleh dilewati).",
     "Pilihan ini menentukan heatmap (tab 2), tabel rinci (tab 3), dan demo langsung (tab 5). Tab 1, 4, dan 6 selalu menampilkan ketiga model."),
    ("Baca tab 1 untuk angka utamanya.",
     "Tab ini menunjukkan seberapa baik model pada topiknya sendiri (in-domain) dibandingkan dengan topik lain (cross-domain)."),
    ("Buka tab 2 untuk melihat di mana model kesulitan.",
     "Heatmap menampilkan setiap pasangan sumber-ke-target; hijau berarti skor lebih tinggi, merah berarti lebih rendah."),
    ("Buka tab 3 untuk melihat efek penggantian kata.",
     "Clean, Low, Medium, dan High dinilai pada judul yang sama, jadi perubahan skor murni berasal dari penggantian kata."),
    ("Gunakan tab 4 bila ingin tahu apakah suatu perbedaan bisa dipercaya.",
     "Tab ini memberi bukti statistik di balik perbandingan pada tab 1 sampai 3."),
    ("Coba judul Anda sendiri di tab 5 (jika sudah disiapkan), lalu baca tab 6 untuk ringkasannya.",
     "Tab 6 memuat temuan dan keterbatasan penelitian, dan bisa diunduh."),
]

INPUTS = """
**Anda tidak perlu mengunggah apa pun untuk membaca hasilnya.** Tab 1 sampai 4 dan tab 6 membaca
file evaluasi yang sudah tersimpan secara otomatis:

| Apa | Dari mana | Dipakai untuk |
|---|---|---|
| Hasil evaluasi (`<model>/complete_evaluation.json`) | *Folder hasil* di sidebar (ditemukan otomatis) | tab 1, 2, 3, 6 |
| Hasil Bayesian (`statistical_analysis/statistical_analysis.json`) | folder yang sama | tab 4 (dan sebagian tab 6) |
| Judul yang Anda ketik | kotak teks di tab 5 | hanya tab 5 |
| Model terlatih untuk prediksi | mesin inferensi terpisah di Hugging Face; bila dashboard dijalankan sendiri, bisa juga checkpoint (`<folder checkpoint>/<model>/<Domain>/best_model.pt`) dan `torch` | hanya tab 5 |

**Pilihan yang bisa Anda atur:** model (sidebar), metrik (menu pilihan di tab 2 dan 3), serta domain dan
tingkat perturbasi (tab 5).
"""

TWO_BASES = """
**Ada dua set judul yang dipakai, dan angkanya tidak boleh dibandingkan satu sama lain.**

| | Set uji penuh | Subset sepadan |
|---|---|---|
| Judul | seluruh 150 judul per domain (750) | hanya judul yang bisa diganti kata-katanya pada *ketiga* level (361 dari 750) |
| Dipakai untuk | in-domain, cross-domain, Source/Target Drop (**hasil kinerja utama**) | Clean / Low / Medium / High |
| Alasan | ukuran kinerja yang paling adil | Clean, Low, Medium, dan High memakai judul yang *identik*, sehingga perubahan F1 disebabkan oleh penggantian kata, bukan oleh perbedaan set judul |

Setiap tab menampilkan banner yang menyebutkan set mana yang dipakai.
"""

LIMITS = [
    "Hanya satu kali pelatihan (satu seed) dan satu checkpoint per model dan domain. Hasilnya menggambarkan checkpoint ini, bukan semua kemungkinan hasil pelatihan.",
    "Hasil penggantian kata hanya memakai judul yang berhasil diganti pada ketiga level (361 dari 750), sehingga cenderung condong ke judul yang mudah diubah.",
    "Belum ada pemeriksaan manual apakah label sebuah judul tetap sama setelah kata-katanya diganti.",
    "Model statistik selesai dengan peringatan: cocok untuk bagian tengah data, tetapi kurang cocok untuk nilai-nilai ekstrem (lihat tab 4).",
    "Demo langsung (tab 5) bergantung pada mesin inferensi terpisah. Setelah lama tidak dipakai mesin itu perlu waktu untuk bangun, dan pemakaian gratisnya dibatasi, jadi satu analisis bisa gagal dan perlu diulang.",
]

# ─────────────────────────────────────────────────────────────────────────────
# GLOSARIUM (istilah, arti dalam bahasa sehari-hari)
# ─────────────────────────────────────────────────────────────────────────────

GLOSSARY: List[Tuple[str, str]] = [
    ("Clickbait / non-clickbait", "Dua kelas yang diprediksi. Judul clickbait berusaha memancing rasa penasaran (kata sensasional, pertanyaan menggoda, informasi yang sengaja ditahan). Di data, label 1 berarti clickbait dan 0 berarti non-clickbait."),
    ("Domain", "Topik berita: Technology, Politics, Health, Sport, atau Education."),
    ("Spesialis", "Model yang di-fine-tune pada satu domain saja. Setiap varian model punya lima spesialis."),
    ("In-domain (topik sendiri)", "Spesialis yang diuji pada judul uji dari domainnya **sendiri**."),
    ("Cross-domain (topik lain)", "Spesialis yang diuji pada judul uji dari domain **lain**. Ada 20 pasangan sumber-ke-target seperti ini."),
    ("Akurasi", "Persentase judul yang diklasifikasikan dengan benar. Bisa terlihat bagus padahal satu kelas jauh lebih banyak daripada kelas lainnya."),
    ("Macro-precision", "Dari judul yang diberi label suatu kelas oleh model, berapa yang benar-benar kelas itu. Dirata-rata untuk kedua kelas."),
    ("Macro-recall", "Dari judul yang memang termasuk suatu kelas, berapa yang berhasil ditemukan model. Dirata-rata untuk kedua kelas."),
    ("Macro-F1", "Gabungan macro-precision dan macro-recall dalam satu angka dari 0 sampai 1 (makin tinggi makin baik). Kedua kelas dihitung sama penting, jadi ukuran ini lebih tepat daripada akurasi saat jumlah kedua kelas tidak seimbang. Ini metrik utama penelitian ini."),
    ("Source Drop (SD)", "Skor spesialis sumber pada domainnya sendiri dikurangi skornya pada domain target. Positif = kinerjanya turun saat dipindah ke topik baru."),
    ("Target Drop (TD)", "Skor spesialis target pada domainnya sendiri dikurangi skor spesialis sumber pada domain itu. Positif = spesialis sumber lebih buruk daripada model yang dilatih langsung pada topik target."),
    ("Perturbasi", "Mengganti sebagian kata dalam judul dengan sinonim dari tesaurus. Penggantinya harus punya jenis kata yang sama, bukan antonim, dan maknanya tetap dekat (cosine similarity IndoBERT antara 0.80 dan 0.95)."),
    ("Clean / Low / Medium / High", "Judul asli, serta versi dengan sekitar 10%, 20%, dan 30% kata yang diganti."),
    ("Prediction flip %", "Persentase judul yang kelas prediksinya berubah setelah katanya diganti. 0% berarti tidak ada prediksi yang berubah."),
    ("Credible interval 95% (CI)", "Rentang yang, berdasarkan model dan data, memuat nilai sebenarnya dengan probabilitas 95%. Bila rentang ini tidak memuat 0, efeknya dianggap jelas; bila memuat 0, data belum bisa membedakan efek tersebut dari nol."),
    ("P(>0)", "Probabilitas bahwa efeknya positif. Nilai di sekitar 0.5 berarti tidak ada arah yang lebih mungkin; mendekati 1 (atau 0) berarti arahnya cukup pasti."),
    ("R-hat, ESS, divergences", "Pemeriksaan apakah model statistik berhasil dipasang dengan andal. Yang diharapkan: R-hat paling tinggi 1.01, ESS besar (jumlah sampel yang efektif independen), dan 0 divergences."),
    ("Posterior predictive check (PPC)", "Membandingkan skor hasil simulasi dari model yang sudah dipasang dengan skor sebenarnya. Bila ada masalah yang ditandai, artinya model belum bisa mereproduksi sebagian ciri data, di sini nilai yang sangat rendah dan sangat tinggi."),
]

# ─────────────────────────────────────────────────────────────────────────────
# TEKS "CARA MEMBACA" PER TAB
# ─────────────────────────────────────────────────────────────────────────────

OVERVIEW_HELP = """
**Pertanyaan yang dijawab (RQ2):** seberapa besar kinerja berubah antara topik yang dipelajari model
dan topik yang belum dipelajarinya?

**Cara membacanya**
- **In-domain (batang "topik sendiri")** = rata-rata kelima spesialis, masing-masing diuji pada domainnya sendiri.
- **Cross-domain (batang "topik lain")** = rata-rata dari 20 pasangan sumber-ke-target.
- **Selisih** = in-domain dikurangi cross-domain. Makin besar selisihnya, makin bergantung model pada topik yang dipelajarinya.
- Gunakan menu metrik untuk berpindah antara Macro-F1, akurasi, macro-precision, dan macro-recall. Macro-F1 adalah yang utama.
- Sumbu vertikal grafik dimulai dari 0.7 agar perbedaan kecil tetap terlihat.
"""

SHIFT_HELP = """
**Pertanyaan yang dijawab (RQ1):** saat spesialis bertemu topik baru, seberapa besar kinerjanya turun?

**Cara membaca heatmap**
- Setiap **baris** adalah spesialis (topik tempat ia dilatih). Setiap **kolom** adalah judul uji tempat ia dinilai.
- **Diagonal** (topik yang sama) adalah skor in-domain. Semua sel di luar diagonal adalah cross-domain.
- **Hijau = skor lebih tinggi, merah = lebih rendah.** Sel merah menandakan perpindahan topik yang sulit.

**Cara membaca Source Drop dan Target Drop**
- *Source Drop*: seberapa banyak spesialis kehilangan kinerja saat dipindah dari topiknya sendiri ke topik lain.
- *Target Drop*: seberapa jauh spesialis itu tertinggal dibandingkan spesialis yang dilatih pada topik target.
- Nilainya dalam poin skor (0.05 = 5 poin pada skala 0 sampai 1). **Positif berarti kinerja hilang.**
- Kedua rata-rata pada tabel ringkasan selalu sama; lihat tabel per pasangan untuk melihat di mana keduanya berbeda.

**Gunanya:** bila Anda berencana memakai spesialis pada topik lain, cari pasangan itu di tabel per pasangan untuk memperkirakan hasilnya.
"""

PERTURB_HELP = """
**Pertanyaan yang dijawab (RQ3):** bila kata-kata dalam judul diganti sinonim, apakah model masih menjawab dengan benar?

**Cara membacanya**
- **Clean** adalah judul asli tanpa perubahan. **Low / Medium / High** mengganti sekitar 10% / 20% / 30% kata.
- Keempatnya memakai **judul yang sama** (subset sepadan), jadi perubahan skor hanya berasal dari penggantian kata.
- **Clean dikurangi level**: positif berarti skor turun; mendekati nol berarti model nyaris tidak terpengaruh; negatif berarti skor naik.
- **Flip %**: persentase prediksi yang berubah. Bandingkan dengan perubahan skor. Model bisa mengubah sebagian prediksi tetapi F1 keseluruhannya tetap sama bila perubahannya terjadi ke dua arah.
- Garis titik-titik adalah cross-domain, garis penuh adalah in-domain.

**Perlu hati-hati:** selisih sekitar 0.01 itu kecil, dan berasal dari satu kali pelatihan. Tab bukti statistik menunjukkan mana yang bisa dibedakan dari kebetulan.
"""

BAYES_HELP = """
**Pertanyaan yang dijawab:** apakah perbedaan pada tab 1 sampai 3 bisa dipercaya, atau mungkin hanya kebetulan?

**Cara kerjanya:** satu model statistik dipasang pada seluruh 300 skor Macro-F1 (3 model × 25 pasangan sumber/target × 4 kondisi).
Setiap baris di bawah adalah satu *perbandingan* (disebut "contrast") beserta perkiraan besarnya.

**Cara membaca satu baris**
- **mean**: perkiraan selisih Macro-F1. Arti tanda positif dan negatif ditulis di judul setiap kelompok.
- **95% CI lower / upper**: rentang nilai yang masuk akal. **Bila rentang ini memuat 0, data belum bisa membedakan efek tersebut dari tidak ada efek.**
- **P(>0)**: probabilitas bahwa selisihnya positif.
- **efek jelas**: penanda cepat. *ya* berarti efeknya jelas; *tidak* berarti belum jelas.

**Kualitas model (angka di baris atas):** pemeriksaan sampling dinyatakan lolos bila R-hat paling tinggi 1.01 dan divergences 0.
"""

LIVE_HELP = """
**Pertanyaan yang dijawab (RQ4):** apakah model terlatih bisa dipakai lewat halaman web, dan apa kata model tentang sebuah judul?

**Yang terjadi saat tombol Analisis ditekan**
1. Spesialis domain yang Anda pilih membaca judul Anda dan memprediksi *clickbait* atau *non-clickbait* beserta **tingkat keyakinan** (probabilitas model untuk prediksi itu).
2. Bila Anda mencentang *Ganti juga kata-katanya*, penggantian sinonim yang sama seperti pada eksperimen diterapkan pada level yang dipilih, lalu model memprediksi lagi pada judul hasil penggantian.

**Cara membaca hasilnya**
- **Tingkat keyakinan** adalah probabilitas dari model itu sendiri. Angka ini bukan jaminan bahwa prediksinya benar.
- **"berubah"** pada prediksi judul yang sudah diganti berarti model sensitif terhadap penggantian tersebut. **"tetap"** berarti tidak.
- Tabel penggantian memuat kata mana yang diganti dan seberapa dekat maknanya (cosine antara 0.80 dan 0.95).
- Peringatan bahwa penggantian tidak memenuhi semua kriteria berarti judul itu akan dikeluarkan dari eksperimen.
"""

SUMMARY_HELP = """
Setiap baris di bawah dibuat langsung dari file hasil yang dimuat, jadi angkanya selalu sama dengan tab lain.
Setiap baris diberi tag set evaluasi asalnya (**set uji penuh** atau **subset sepadan**) atau **Bayesian**.
"""

# Contoh judul dari dataset (judul dan label sudah diverifikasi di dataset/data/*.csv)
EXAMPLE_HEADLINES: Dict[str, Tuple[str, str]] = {
    "Contoh clickbait (Technology)": ("Technology", "Apakah Telkomsel 5G Benar-Benar Lebih Cepat dari WiFi?"),
    "Contoh non-clickbait (Technology)": ("Technology", "Komdigi: Banyak Paket Internet Belum Penuhi Aturan Kuota Tak Hangus"),
    "Contoh clickbait (Health)": ("Health", "Wanita 108 Tahun Masih Bugar, Begini Rutinitasnya Biar Panjang Umur"),
}

MODEL_BLURBS: Dict[str, str] = {
    "base": "IndoBERT base (indobenchmark/indobert-base-p1)",
    "large": "IndoBERT large (indobenchmark/indobert-large-p1)",
    "lite": "IndoBERT lite (indobenchmark/indobert-lite-base-p1), varian yang lebih ringan",
}
