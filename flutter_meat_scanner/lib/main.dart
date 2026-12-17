import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'meat_classifier.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(const FreshMeatScannerApp());
}

class FreshMeatScannerApp extends StatelessWidget {
  const FreshMeatScannerApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Fresh Meat Scanner',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFFB91C1C),
          brightness: Brightness.light,
        ),
        scaffoldBackgroundColor: Colors.white,
      ),
      home: const FreshMeatHomeFlow(),
    );
  }
}

class FreshMeatHomeFlow extends StatefulWidget {
  const FreshMeatHomeFlow({super.key});

  @override
  State<FreshMeatHomeFlow> createState() => _FreshMeatHomeFlowState();
}

class _FreshMeatHomeFlowState extends State<FreshMeatHomeFlow> {
  final MeatClassifier _classifier = MeatClassifier();
  final ImagePicker _picker = ImagePicker();

  int _screenIndex = 0; // 0 = Hero, 1 = Scanner, 2 = Result
  Uint8List? _selectedBytes;
  String? _selectedSampleKey;
  bool _isAnalyzing = false;
  ScanResult? _currentResult;
  double _camOpacity = 0.45;
  final List<ScanResult> _history = [];

  @override
  void initState() {
    super.initState();
    _classifier.init();
  }

  @override
  void dispose() {
    _classifier.dispose();
    super.dispose();
  }

  void _showSnack(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).clearSnackBars();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(msg, style: const TextStyle(fontWeight: FontWeight.w600)),
        behavior: SnackBarBehavior.floating,
        backgroundColor: const Color(0xFF09090B),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? picked = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 92,
      );
      if (picked == null) return;
      final bytes = await picked.readAsBytes();
      setState(() {
        _selectedBytes = bytes;
        _selectedSampleKey = null;
        _screenIndex = 1;
      });
    } catch (e) {
      _showSnack('Gagal mengambil gambar: $e');
    }
  }

  Future<void> _pickSample(String key) async {
    final assetPath = 'assets/samples/sample_$key.jpg';
    final data = await rootBundle.load(assetPath);
    setState(() {
      _selectedBytes = data.buffer.asUint8List();
      _selectedSampleKey = key;
      _screenIndex = 1;
    });
    _showSnack('Sampel dipilih: ${key.replaceAll('_', '-').toUpperCase()}');
  }

  Future<void> _runAnalysis() async {
    if (_selectedBytes == null) {
      _showSnack('Pilih foto daging terlebih dahulu.');
      return;
    }
    setState(() => _isAnalyzing = true);
    try {
      final res = await _classifier.classifyBytes(_selectedBytes!);
      setState(() {
        _currentResult = res;
        _camOpacity = 0.45;
        _history.insert(0, res);
        if (_history.length > 12) _history.removeLast();
        _screenIndex = 2;
      });
    } catch (e) {
      _showSnack('Error inferensi: $e');
    } finally {
      if (mounted) setState(() => _isAnalyzing = false);
    }
  }

  void _openHistorySheet() {
    showModalBottomSheet(
      context: context,
      backgroundColor: const Color(0xFF09090B),
      isScrollControlled: true,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(30)),
      ),
      builder: (ctx) {
        return SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 14, 20, 22),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Center(
                  child: Container(
                    width: 42,
                    height: 4,
                    decoration: BoxDecoration(
                      color: Colors.white24,
                      borderRadius: BorderRadius.circular(99),
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text(
                      'Model Specs & History',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 18,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    IconButton(
                      onPressed: () => Navigator.pop(ctx),
                      icon: const Icon(Icons.close, color: Colors.white70),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                Row(
                  children: [
                    Expanded(
                      child: _specTile('Engine', 'TFLite FP16', '4.95 MB Offline'),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: _specTile('Backbone', 'MobileNetV2', '98.24% Test Acc'),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                const Text(
                  'RIWAYAT SCAN SESI INI',
                  style: TextStyle(
                    color: Colors.white54,
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 1.1,
                  ),
                ),
                const SizedBox(height: 10),
                if (_history.isEmpty)
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 16),
                    child: Text(
                      'Belum ada riwayat scan.',
                      style: TextStyle(color: Colors.white54, fontSize: 13),
                    ),
                  )
                else
                  ConstrainedBox(
                    constraints: const BoxConstraints(maxHeight: 280),
                    child: ListView.separated(
                      shrinkWrap: true,
                      itemCount: _history.length,
                      separatorBuilder: (_, __) => const SizedBox(height: 8),
                      itemBuilder: (_, idx) {
                        final item = _history[idx];
                        final hh = item.timestamp.hour.toString().padLeft(2, '0');
                        final mm = item.timestamp.minute.toString().padLeft(2, '0');
                        return InkWell(
                          onTap: () {
                            Navigator.pop(ctx);
                            setState(() {
                              _currentResult = item;
                              _camOpacity = 0.45;
                              _screenIndex = 2;
                            });
                          },
                          borderRadius: BorderRadius.circular(16),
                          child: Container(
                            padding: const EdgeInsets.all(10),
                            decoration: BoxDecoration(
                              color: const Color(0xFF18181B),
                              borderRadius: BorderRadius.circular(16),
                              border: Border.all(color: Colors.white12),
                            ),
                            child: Row(
                              children: [
                                ClipRRect(
                                  borderRadius: BorderRadius.circular(10),
                                  child: Image.memory(
                                    item.originalBytes,
                                    width: 48,
                                    height: 48,
                                    fit: BoxFit.cover,
                                  ),
                                ),
                                const SizedBox(width: 12),
                                Expanded(
                                  child: Column(
                                    crossAxisAlignment: CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        item.meta.title,
                                        style: const TextStyle(
                                          color: Colors.white,
                                          fontWeight: FontWeight.w800,
                                          fontSize: 13.5,
                                        ),
                                      ),
                                      Text(
                                        '${item.confidence.toStringAsFixed(1)}% • ${item.latencyMs.toStringAsFixed(0)} ms • $hh:$mm',
                                        style: const TextStyle(
                                          color: Colors.white60,
                                          fontSize: 11.5,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                Container(
                                  width: 10,
                                  height: 10,
                                  decoration: BoxDecoration(
                                    color: item.meta.statusColor,
                                    shape: BoxShape.circle,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        );
                      },
                    ),
                  ),
                const SizedBox(height: 14),
                const Text(
                  'Visi Komputer — Telkom University Kampus Surabaya\nMobileNetV2 Transfer Learning + On-Device Spatial CAM',
                  style: TextStyle(color: Colors.white38, fontSize: 11),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _specTile(String label, String val, String sub) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFF18181B),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(label, style: const TextStyle(color: Colors.white54, fontSize: 10.5)),
          const SizedBox(height: 2),
          Text(
            val,
            style: const TextStyle(
              color: Colors.white,
              fontWeight: FontWeight.w800,
              fontSize: 14.5,
            ),
          ),
          Text(sub, style: const TextStyle(color: Colors.white54, fontSize: 10.5)),
        ],
      ),
    );
  }

  Widget _circleIconButton({
    required IconData icon,
    required VoidCallback onTap,
    Color bg = const Color(0xFF09090B),
    int? badgeCount,
  }) {
    return GestureDetector(
      onTap: onTap,
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          Container(
            width: 44,
            height: 44,
            decoration: BoxDecoration(color: bg, shape: BoxShape.circle),
            child: Icon(icon, color: Colors.white, size: 20),
          ),
          if (badgeCount != null)
            Positioned(
              top: -3,
              right: -3,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 2),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(99),
                  boxShadow: const [
                    BoxShadow(color: Colors.black26, blurRadius: 4, offset: Offset(0, 2)),
                  ],
                ),
                child: Text(
                  '$badgeCount',
                  style: const TextStyle(
                    color: Color(0xFFB91C1C),
                    fontSize: 10,
                    fontWeight: FontWeight.w900,
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: _screenIndex == 0,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && _screenIndex > 0) {
          setState(() => _screenIndex = _screenIndex - 1);
        }
      },
      child: Scaffold(
        body: Stack(
          children: [
            AnimatedSwitcher(
              duration: const Duration(milliseconds: 260),
              child: _screenIndex == 0
                  ? _buildHeroScreen()
                  : _screenIndex == 1
                      ? _buildScannerScreen()
                      : _buildResultScreen(),
            ),
            if (_isAnalyzing)
              Container(
                color: Colors.black.withValues(alpha: 0.78),
                child: const Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      CircularProgressIndicator(
                        color: Color(0xFFDC2626),
                        strokeWidth: 4,
                      ),
                      SizedBox(height: 16),
                      Text(
                        'Menganalisis Citra Daging...',
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 16,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                      SizedBox(height: 4),
                      Text(
                        'Menjalankan MobileNetV2 TFLite + Spatial CAM',
                        style: TextStyle(color: Colors.white70, fontSize: 12),
                      ),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  // =========================================================================
  // SCREEN 1: HERO SPLASH (Matching Reference Center Crimson Screen)
  // =========================================================================
  Widget _buildHeroScreen() {
    return Container(
      key: const ValueKey('hero'),
      decoration: const BoxDecoration(
        gradient: RadialGradient(
          center: Alignment(0.0, -0.15),
          radius: 1.05,
          colors: [
            Color(0xFFC81E1E),
            Color(0xFF991B1B),
            Color(0xFF540808),
          ],
        ),
      ),
      child: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            return SingleChildScrollView(
              physics: const BouncingScrollPhysics(),
              child: ConstrainedBox(
                constraints: BoxConstraints(minHeight: constraints.maxHeight),
                child: IntrinsicHeight(
                  child: Column(
                    children: [
                      Padding(
                        padding: const EdgeInsets.fromLTRB(20, 14, 20, 8),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            _circleIconButton(
                              icon: Icons.grid_view_rounded,
                              onTap: _openHistorySheet,
                            ),
                            _circleIconButton(
                              icon: Icons.history_rounded,
                              bg: const Color(0xFFDC2626),
                              badgeCount: _history.length,
                              onTap: _openHistorySheet,
                            ),
                          ],
                        ),
                      ),
                      const Spacer(),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          _glassPill('99.1% ★'),
                          const SizedBox(width: 10),
                          _glassPill('100% Offline AI'),
                        ],
                      ),
                      const SizedBox(height: 16),
                      Text(
                        'FRESH MEAT',
                        style: TextStyle(
                          color: Colors.white.withValues(alpha: 0.85),
                          fontSize: 20,
                          fontWeight: FontWeight.w800,
                          letterSpacing: 4.2,
                        ),
                      ),
                      const Text(
                        'SCANNER',
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 58,
                          fontWeight: FontWeight.w900,
                          height: 0.96,
                          letterSpacing: 1.8,
                          shadows: [
                            Shadow(color: Colors.black45, blurRadius: 24, offset: Offset(0, 10)),
                          ],
                        ),
                      ),
                      const SizedBox(height: 18),
                      Stack(
                        alignment: Alignment.center,
                        children: [
                          Container(
                            width: 236,
                            height: 236,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              border: Border.all(
                                color: Colors.white.withValues(alpha: 0.30),
                                width: 2,
                              ),
                            ),
                          ),
                          Container(
                            width: 214,
                            height: 214,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              border: Border.all(color: Colors.white, width: 4.5),
                              boxShadow: const [
                                BoxShadow(
                                  color: Colors.black54,
                                  blurRadius: 34,
                                  offset: Offset(0, 18),
                                ),
                              ],
                            ),
                            child: ClipOval(
                              child: Image.asset(
                                'assets/samples/sample_fresh.jpg',
                                fit: BoxFit.cover,
                              ),
                            ),
                          ),
                          Positioned(
                            bottom: 4,
                            child: Container(
                              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                              decoration: BoxDecoration(
                                color: const Color(0xFF09090B),
                                borderRadius: BorderRadius.circular(99),
                                boxShadow: const [
                                  BoxShadow(color: Colors.black45, blurRadius: 12),
                                ],
                              ),
                              child: const Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(Icons.circle, color: Color(0xFF22C55E), size: 9),
                                  SizedBox(width: 6),
                                  Text(
                                    'MobileNetV2 TFLite Ready',
                                    style: TextStyle(
                                      color: Colors.white,
                                      fontSize: 11,
                                      fontWeight: FontWeight.w700,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 16),
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 34),
                        child: Text(
                          'Klasifikasi mutu daging Fresh, Half-Fresh, & Spoiled langsung di HP tanpa internet, lengkap dengan peta atensi CAM XAI.',
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            color: Colors.white.withValues(alpha: 0.85),
                            fontSize: 12.5,
                            height: 1.45,
                          ),
                        ),
                      ),
                      const Spacer(),
                      Padding(
                        padding: const EdgeInsets.fromLTRB(22, 12, 22, 22),
                        child: Column(
                          children: [
                            SizedBox(
                              width: double.infinity,
                              height: 56,
                              child: ElevatedButton.icon(
                                onPressed: () => setState(() => _screenIndex = 1),
                                style: ElevatedButton.styleFrom(
                                  backgroundColor: Colors.white,
                                  foregroundColor: const Color(0xFF09090B),
                                  elevation: 10,
                                  shape: const StadiumBorder(),
                                ),
                                icon: const Icon(Icons.camera_alt_rounded, size: 21),
                                label: const Text(
                                  'Scan Meat Freshness',
                                  style: TextStyle(fontSize: 15.5, fontWeight: FontWeight.w800),
                                ),
                              ),
                            ),
                            const SizedBox(height: 10),
                            SizedBox(
                              width: double.infinity,
                              height: 46,
                              child: OutlinedButton.icon(
                                onPressed: () => _pickImage(ImageSource.gallery),
                                style: OutlinedButton.styleFrom(
                                  foregroundColor: Colors.white,
                                  backgroundColor: Colors.black.withValues(alpha: 0.22),
                                  side: BorderSide(color: Colors.white.withValues(alpha: 0.38)),
                                  shape: const StadiumBorder(),
                                ),
                                icon: const Icon(Icons.photo_library_rounded, size: 18),
                                label: const Text(
                                  'Ambil Foto dari Galeri',
                                  style: TextStyle(fontSize: 13.5, fontWeight: FontWeight.w700),
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }

  Widget _glassPill(String text) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.28),
        borderRadius: BorderRadius.circular(99),
        border: Border.all(color: Colors.white.withValues(alpha: 0.20)),
      ),
      child: Text(
        text,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 12,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }

  // =========================================================================
  // SCREEN 2: CAMERA & GALLERY SCANNER (Matching Reference Left White Card)
  // =========================================================================
  Widget _buildScannerScreen() {
    return Container(
      key: const ValueKey('scanner'),
      color: Colors.white,
      child: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 14, 20, 6),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  _circleIconButton(
                    icon: Icons.arrow_back_ios_new_rounded,
                    onTap: () => setState(() => _screenIndex = 0),
                  ),
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                    decoration: BoxDecoration(
                      color: const Color(0xFF09090B),
                      borderRadius: BorderRadius.circular(99),
                    ),
                    child: const Text(
                      'MobileNetV2 • TFLite',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 11.5,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  _circleIconButton(
                    icon: Icons.history_rounded,
                    bg: const Color(0xFFDC2626),
                    badgeCount: _history.length,
                    onTap: _openHistorySheet,
                  ),
                ],
              ),
            ),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(20, 8, 20, 20),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Inspect Meat Cut',
                      style: TextStyle(
                        fontSize: 28,
                        fontWeight: FontWeight.w900,
                        letterSpacing: -0.5,
                        color: Color(0xFF09090B),
                      ),
                    ),
                    const SizedBox(height: 4),
                    const Text(
                      'Ambil foto dengan kamera HP, pilih dari galeri, atau uji sampel dataset bawaan.',
                      style: TextStyle(fontSize: 13, color: Color(0xFF71717A)),
                    ),
                    const SizedBox(height: 16),

                    // Preview Container
                    AspectRatio(
                      aspectRatio: 1.04,
                      child: Container(
                        decoration: BoxDecoration(
                          color: const Color(0xFF141416),
                          borderRadius: BorderRadius.circular(28),
                          boxShadow: [
                            BoxShadow(
                              color: Colors.black.withValues(alpha: 0.12),
                              blurRadius: 20,
                              offset: const Offset(0, 10),
                            ),
                          ],
                        ),
                        clipBehavior: Clip.antiAlias,
                        child: _selectedBytes != null
                            ? Image.memory(_selectedBytes!, fit: BoxFit.cover)
                            : const Center(
                                child: Padding(
                                  padding: EdgeInsets.all(24),
                                  child: Column(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      CircleAvatar(
                                        radius: 32,
                                        backgroundColor: Colors.white12,
                                        child: Icon(
                                          Icons.camera_alt_outlined,
                                          color: Colors.white,
                                          size: 30,
                                        ),
                                      ),
                                      SizedBox(height: 12),
                                      Text(
                                        'Belum ada foto daging dipilih',
                                        style: TextStyle(
                                          color: Colors.white,
                                          fontWeight: FontWeight.w700,
                                          fontSize: 14,
                                        ),
                                      ),
                                      SizedBox(height: 4),
                                      Text(
                                        'Ketuk Kamera HP, Galeri, atau Sampel di bawah',
                                        textAlign: TextAlign.center,
                                        style: TextStyle(
                                          color: Colors.white54,
                                          fontSize: 12,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                      ),
                    ),
                    const SizedBox(height: 16),

                    // Native Camera + Gallery Buttons
                    Row(
                      children: [
                        Expanded(
                          child: SizedBox(
                            height: 48,
                            child: ElevatedButton.icon(
                              onPressed: () => _pickImage(ImageSource.camera),
                              style: ElevatedButton.styleFrom(
                                backgroundColor: const Color(0xFF09090B),
                                foregroundColor: Colors.white,
                                elevation: 0,
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(16),
                                ),
                              ),
                              icon: const Icon(Icons.camera_alt_rounded, size: 19),
                              label: const Text(
                                'Kamera HP',
                                style: TextStyle(fontWeight: FontWeight.w700, fontSize: 13.5),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: SizedBox(
                            height: 48,
                            child: OutlinedButton.icon(
                              onPressed: () => _pickImage(ImageSource.gallery),
                              style: OutlinedButton.styleFrom(
                                foregroundColor: const Color(0xFF09090B),
                                backgroundColor: const Color(0xFFF4F4F5),
                                side: const BorderSide(color: Color(0xFFD4D4D8)),
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(16),
                                ),
                              ),
                              icon: const Icon(Icons.photo_library_rounded, size: 19),
                              label: const Text(
                                'Galeri HP',
                                style: TextStyle(fontWeight: FontWeight.w700, fontSize: 13.5),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 16),

                    const Text(
                      'QUICK DEMO DATASET (UJI CEPAT PRESENTASI)',
                      style: TextStyle(
                        fontSize: 10.5,
                        fontWeight: FontWeight.w800,
                        letterSpacing: 0.9,
                        color: Color(0xFF71717A),
                      ),
                    ),
                    const SizedBox(height: 8),

                    // Black Pill Chips matching Grilling | Broiling | Pan-Seared
                    Row(
                      children: [
                        _sampleBlackPill('Fresh', 'fresh'),
                        const SizedBox(width: 8),
                        _sampleBlackPill('Half-Fresh', 'half_fresh'),
                        const SizedBox(width: 8),
                        _sampleBlackPill('Spoiled', 'spoiled'),
                      ],
                    ),
                    const SizedBox(height: 20),

                    // Crimson Red CTA Pill matching Explore All Short Loin Cuts
                    SizedBox(
                      width: double.infinity,
                      height: 56,
                      child: ElevatedButton.icon(
                        onPressed: _selectedBytes == null ? null : _runAnalysis,
                        style: ElevatedButton.styleFrom(
                          backgroundColor: const Color(0xFFCC1F1F),
                          disabledBackgroundColor: const Color(0xFFE4E4E7),
                          foregroundColor: Colors.white,
                          elevation: _selectedBytes == null ? 0 : 8,
                          shadowColor: const Color(0xFF991B1B).withValues(alpha: 0.45),
                          shape: const StadiumBorder(),
                        ),
                        icon: const Icon(Icons.auto_awesome_rounded, size: 20),
                        label: const Text(
                          'Analyze Freshness with AI',
                          style: TextStyle(fontSize: 15.5, fontWeight: FontWeight.w800),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _sampleBlackPill(String label, String key) {
    final active = _selectedSampleKey == key;
    return Expanded(
      child: GestureDetector(
        onTap: () => _pickSample(key),
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 10),
          decoration: BoxDecoration(
            color: active ? const Color(0xFFB91C1C) : const Color(0xFF09090B),
            borderRadius: BorderRadius.circular(99),
          ),
          alignment: Alignment.center,
          child: Text(
            label,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 12,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
      ),
    );
  }

  // =========================================================================
  // SCREEN 3: RESULT + CAM XAI (Matching Reference Right White + Black Sheet)
  // =========================================================================
  Widget _buildResultScreen() {
    final res = _currentResult;
    if (res == null) return _buildScannerScreen();

    final camOn = _camOpacity > 0.01;
    final barColors = {
      'Fresh': const Color(0xFF22C55E),
      'Half-Fresh': const Color(0xFFF59E0B),
      'Spoiled': const Color(0xFFEF4444),
    };

    return Container(
      key: const ValueKey('result'),
      color: Colors.white,
      child: SafeArea(
        bottom: false,
        child: Column(
          children: [
            // Top bar on White Stage
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 8),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  _circleIconButton(
                    icon: Icons.arrow_back_ios_new_rounded,
                    onTap: () => setState(() => _screenIndex = 1),
                  ),
                  GestureDetector(
                    onTap: () => setState(() => _camOpacity = camOn ? 0.0 : 0.45),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 9),
                      decoration: BoxDecoration(
                        color: camOn ? const Color(0xFFDC2626) : const Color(0xFFE4E4E7),
                        borderRadius: BorderRadius.circular(99),
                      ),
                      child: Text(
                        camOn ? 'CAM XAI: ON' : 'CAM XAI: OFF',
                        style: TextStyle(
                          color: camOn ? Colors.white : const Color(0xFF09090B),
                          fontSize: 11.5,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                  ),
                  _circleIconButton(
                    icon: Icons.history_rounded,
                    badgeCount: _history.length,
                    onTap: _openHistorySheet,
                  ),
                ],
              ),
            ),

            // Photo + Interactive Heatmap Overlay
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 20),
              child: Column(
                children: [
                  ClipRRect(
                    borderRadius: BorderRadius.circular(26),
                    child: SizedBox(
                      width: double.infinity,
                      height: 225,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          Image.memory(res.originalBytes, fit: BoxFit.cover),
                          Opacity(
                            opacity: _camOpacity,
                            child: Image.memory(res.heatmapPngBytes, fit: BoxFit.cover),
                          ),
                        ],
                      ),
                    ),
                  ),
                  Row(
                    children: [
                      const Text(
                        'Original',
                        style: TextStyle(
                          fontSize: 11,
                          fontWeight: FontWeight.w700,
                          color: Color(0xFF71717A),
                        ),
                      ),
                      Expanded(
                        child: Slider(
                          value: _camOpacity,
                          min: 0.0,
                          max: 0.85,
                          activeColor: const Color(0xFFB91C1C),
                          onChanged: (v) => setState(() => _camOpacity = v),
                        ),
                      ),
                      Text(
                        'CAM ${(_camOpacity * 100).round()}%',
                        style: const TextStyle(
                          fontSize: 11,
                          fontWeight: FontWeight.w700,
                          color: Color(0xFF71717A),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),

            // Bottom Jet-Black Rounded Detail Sheet (Exact Reference Match!)
            Expanded(
              child: Container(
                width: double.infinity,
                decoration: const BoxDecoration(
                  color: Color(0xFF09090B),
                  borderRadius: BorderRadius.vertical(top: Radius.circular(34)),
                ),
                child: SingleChildScrollView(
                  padding: const EdgeInsets.fromLTRB(22, 20, 22, 26),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
                            decoration: BoxDecoration(
                              color: res.meta.statusColor,
                              borderRadius: BorderRadius.circular(99),
                            ),
                            child: Text(
                              res.meta.badgeText,
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 11,
                                fontWeight: FontWeight.w800,
                                letterSpacing: 0.6,
                              ),
                            ),
                          ),
                          Text(
                            '${res.confidence.toStringAsFixed(1)}%',
                            style: const TextStyle(
                              color: Colors.white,
                              fontSize: 22,
                              fontWeight: FontWeight.w900,
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 10),
                      Text(
                        res.meta.title,
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 32,
                          fontWeight: FontWeight.w900,
                          height: 1.05,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        '★ MobileNetV2 TFLite  •  ${res.latencyMs.toStringAsFixed(0)} ms  •  ${res.meta.subtitle}',
                        style: const TextStyle(color: Colors.white60, fontSize: 11.5),
                      ),
                      const SizedBox(height: 12),

                      // White Rounded Feature Pills (Exact Reference Match!)
                      Wrap(
                        spacing: 7,
                        runSpacing: 7,
                        children: res.meta.tags
                            .map(
                              (tag) => Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 12,
                                  vertical: 6,
                                ),
                                decoration: BoxDecoration(
                                  color: Colors.white,
                                  borderRadius: BorderRadius.circular(99),
                                ),
                                child: Text(
                                  tag,
                                  style: const TextStyle(
                                    color: Color(0xFF09090B),
                                    fontSize: 11,
                                    fontWeight: FontWeight.w800,
                                  ),
                                ),
                              ),
                            )
                            .toList(),
                      ),
                      const SizedBox(height: 14),

                      // Probability Bars
                      Container(
                        padding: const EdgeInsets.all(14),
                        decoration: BoxDecoration(
                          color: const Color(0xFF141417),
                          borderRadius: BorderRadius.circular(18),
                          border: Border.all(color: Colors.white12),
                        ),
                        child: Column(
                          children: MeatClassifier.classes.map((cls) {
                            final pct = (res.probabilities[cls] ?? 0.0).clamp(0.0, 100.0);
                            return Padding(
                              padding: const EdgeInsets.symmetric(vertical: 4),
                              child: Row(
                                children: [
                                  SizedBox(
                                    width: 74,
                                    child: Text(
                                      cls,
                                      style: const TextStyle(
                                        color: Colors.white,
                                        fontSize: 11.5,
                                        fontWeight: FontWeight.w700,
                                      ),
                                    ),
                                  ),
                                  Expanded(
                                    child: ClipRRect(
                                      borderRadius: BorderRadius.circular(99),
                                      child: LinearProgressIndicator(
                                        value: pct / 100.0,
                                        minHeight: 8,
                                        backgroundColor: const Color(0xFF27272A),
                                        color: barColors[cls],
                                      ),
                                    ),
                                  ),
                                  SizedBox(
                                    width: 48,
                                    child: Text(
                                      '${pct.toStringAsFixed(1)}%',
                                      textAlign: TextAlign.right,
                                      style: const TextStyle(
                                        color: Colors.white,
                                        fontSize: 11.5,
                                        fontWeight: FontWeight.w700,
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            );
                          }).toList(),
                        ),
                      ),
                      const SizedBox(height: 12),

                      // Biochemical & Food Safety Box
                      Container(
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: const Color(0xFF141417),
                          borderRadius: BorderRadius.circular(14),
                          border: const Border(
                            left: BorderSide(color: Color(0xFFDC2626), width: 3.5),
                          ),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              'Biokimia: ${res.meta.biochemical}',
                              style: const TextStyle(
                                color: Colors.white70,
                                fontSize: 11.5,
                                height: 1.4,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Text(
                              'Rekomendasi: ${res.meta.recommendation}',
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 11.5,
                                fontWeight: FontWeight.w600,
                                height: 1.4,
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: 16),

                      SizedBox(
                        width: double.infinity,
                        height: 54,
                        child: ElevatedButton(
                          onPressed: () => setState(() => _screenIndex = 1),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFFCC1F1F),
                            foregroundColor: Colors.white,
                            shape: const StadiumBorder(),
                          ),
                          child: const Text(
                            'Scan Another Meat Cut',
                            style: TextStyle(fontSize: 15, fontWeight: FontWeight.w800),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
