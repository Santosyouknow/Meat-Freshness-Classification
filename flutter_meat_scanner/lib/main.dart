import 'dart:ui';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'meat_classifier.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setSystemUIOverlayStyle(
    const SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      statusBarIconBrightness: Brightness.light,
    ),
  );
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
          seedColor: const Color(0xFFDC2626),
          brightness: Brightness.light,
        ),
        scaffoldBackgroundColor: const Color(0xFF09090B),
      ),
      home: const MeatScannerHome(),
    );
  }
}

class MeatScannerHome extends StatefulWidget {
  const MeatScannerHome({super.key});

  @override
  State<MeatScannerHome> createState() => _MeatScannerHomeState();
}

class _MeatScannerHomeState extends State<MeatScannerHome>
    with SingleTickerProviderStateMixin {
  final MeatClassifier _classifier = MeatClassifier();
  final ImagePicker _picker = ImagePicker();

  late final AnimationController _scanBeamCtrl;

  // 0 = Hero, 1 = Scanner, 2 = Diagnosis Result
  int _screenIndex = 0;

  // Dual-Model Selection (MobileNetV2 vs EfficientNetB0)
  MeatModelType _selectedModel = MeatModelType.mobileNetV2;

  Uint8List? _selectedBytes;
  String _selectedSampleKey = '';
  bool _isAnalyzing = false;
  bool _isSwitchingModel = false;
  String? _statusMessage;

  ScanResult? _currentResult;
  bool _showHeatmap = true;
  double _heatmapOpacity = 0.55;
  final List<ScanResult> _history = [];

  @override
  void initState() {
    super.initState();
    _scanBeamCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1450),
    )..repeat(reverse: true);
    _warmupDefaultModel();
  }

  Future<void> _warmupDefaultModel() async {
    try {
      await _classifier.loadModel(_selectedModel);
      if (mounted) setState(() {});
    } catch (_) {
      // Lazy load during first inference if warmup skipped in test env
    }
  }

  @override
  void dispose() {
    _scanBeamCtrl.dispose();
    _classifier.dispose();
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? file = await _picker.pickImage(
        source: source,
        maxWidth: 1280,
        maxHeight: 1280,
        imageQuality: 92,
      );
      if (file == null) return;
      final bytes = await file.readAsBytes();
      setState(() {
        _selectedBytes = bytes;
        _selectedSampleKey = '';
        _screenIndex = 1;
        _statusMessage = null;
      });
    } catch (e) {
      _showToast('Gagal mengakses ${source == ImageSource.camera ? "kamera" : "galeri"}: $e');
    }
  }

  Future<void> _loadSample(String key, String assetPath) async {
    try {
      final data = await rootBundle.load(assetPath);
      setState(() {
        _selectedBytes = data.buffer.asUint8List();
        _selectedSampleKey = key;
        _screenIndex = 1;
        _statusMessage = null;
      });
    } catch (e) {
      _showToast('Gagal memuat sampel: $e');
    }
  }

  Future<void> _analyzeSelectedImage() async {
    if (_selectedBytes == null) {
      _showToast('Pilih foto dari Kamera, Galeri, atau Sampel Uji dulu.');
      return;
    }
    setState(() {
      _isAnalyzing = true;
      _statusMessage = 'Menjalankan ${_selectedModel.displayName} TFLite...';
    });
    // Allow loading UI frame to render cleanly before native TFLite inference
    await Future<void>.delayed(const Duration(milliseconds: 40));

    try {
      final result = await _classifier.classifyBytes(
        _selectedBytes!,
        modelType: _selectedModel,
      );
      if (!mounted) return;
      setState(() {
        _currentResult = result;
        _history.insert(0, result);
        if (_history.length > 25) _history.removeLast();
        _showHeatmap = true;
        _heatmapOpacity = 0.55;
        _screenIndex = 2;
        _isAnalyzing = false;
        _statusMessage = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _isAnalyzing = false;
        _statusMessage = null;
      });
      _showToast('Gagal menganalisis citra: $e');
    }
  }

  Future<void> _switchModelOnResult(MeatModelType newModel) async {
    final prev = _currentResult;
    if (prev == null || newModel == _selectedModel || _isSwitchingModel) return;

    setState(() {
      _selectedModel = newModel;
      _isSwitchingModel = true;
    });
    await Future<void>.delayed(const Duration(milliseconds: 40));

    try {
      final updated = await _classifier.classifyBytes(
        prev.rawInputBytes,
        modelType: newModel,
      );
      if (!mounted) return;
      setState(() {
        _currentResult = updated;
        _history.insert(0, updated);
        if (_history.length > 25) _history.removeLast();
        _isSwitchingModel = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _selectedModel = prev.modelType;
        _isSwitchingModel = false;
      });
      _showToast('Gagal mengganti model: $e');
    }
  }

  void _showToast(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(msg, style: const TextStyle(fontWeight: FontWeight.w600)),
        behavior: SnackBarBehavior.floating,
        backgroundColor: const Color(0xFF18181B),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      ),
    );
  }

  void _openHistoryAndInfoSheet() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: const Color(0xFF0E0E12),
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(30)),
      ),
      builder: (ctx) {
        return DraggableScrollableSheet(
          expand: false,
          initialChildSize: 0.68,
          maxChildSize: 0.90,
          minChildSize: 0.42,
          builder: (_, scrollCtrl) {
            return ListView(
              controller: scrollCtrl,
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 28),
              children: [
                Center(
                  child: Container(
                    width: 44,
                    height: 5,
                    decoration: BoxDecoration(
                      color: Colors.white24,
                      borderRadius: BorderRadius.circular(99),
                    ),
                  ),
                ),
                const SizedBox(height: 18),
                Row(
                  children: [
                    ClipRRect(
                      borderRadius: BorderRadius.circular(12),
                      child: Image.asset(
                        'assets/logo/app_logo_3d.png',
                        width: 40,
                        height: 40,
                        fit: BoxFit.cover,
                      ),
                    ),
                    const SizedBox(width: 12),
                    const Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Dual-AI Engine & Riwayat',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 18,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                          Text(
                            '100% Offline TensorFlow Lite FP16',
                            style: TextStyle(color: Colors.white54, fontSize: 12),
                          ),
                        ],
                      ),
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                      decoration: BoxDecoration(
                        color: const Color(0xFF10B981).withValues(alpha: 0.16),
                        borderRadius: BorderRadius.circular(99),
                        border: Border.all(
                          color: const Color(0xFF10B981).withValues(alpha: 0.45),
                        ),
                      ),
                      child: const Text(
                        'OFFLINE',
                        style: TextStyle(
                          color: Color(0xFF34D399),
                          fontSize: 10.5,
                          fontWeight: FontWeight.w800,
                          letterSpacing: 0.8,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                Row(
                  children: [
                    Expanded(
                      child: _engineSpecTile(
                        title: 'MobileNetV2',
                        badge: 'Fast Edge',
                        acc: '98.24%',
                        params: '2.62M · 4.95 MB',
                        active: _selectedModel == MeatModelType.mobileNetV2,
                        onTap: () {
                          setState(() => _selectedModel = MeatModelType.mobileNetV2);
                          Navigator.pop(ctx);
                        },
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: _engineSpecTile(
                        title: 'EfficientNetB0',
                        badge: 'Best Acc',
                        acc: '99.12%',
                        params: '4.41M · 8.5 MB',
                        active: _selectedModel == MeatModelType.efficientNetB0,
                        onTap: () {
                          setState(() => _selectedModel = MeatModelType.efficientNetB0);
                          Navigator.pop(ctx);
                        },
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: const Color(0xFF16161C),
                    borderRadius: BorderRadius.circular(18),
                    border: Border.all(color: Colors.white10),
                  ),
                  child: const Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Spesifikasi Eksperimen IEEE (Seed = 42)',
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 12.5,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                      SizedBox(height: 6),
                      Text(
                        'Dataset: 2.266 citra Kaggle (Split 70/15/15) · Spoiled Recall: 100.00% (0 daging busuk lolos) · XAI: Dual-Output Spatial CAM 7×7.',
                        style: TextStyle(color: Colors.white60, fontSize: 11.5, height: 1.45),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 20),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text(
                      'Riwayat Pindaian Sesi Ini',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    Text(
                      '${_history.length} scan',
                      style: const TextStyle(color: Colors.white54, fontSize: 12),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                if (_history.isEmpty)
                  Container(
                    padding: const EdgeInsets.all(22),
                    decoration: BoxDecoration(
                      color: const Color(0xFF16161C),
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(color: Colors.white10),
                    ),
                    child: const Text(
                      'Belum ada riwayat pindaian.\nMulai scan daging untuk melihat log hasil & perbandingan model.',
                      textAlign: TextAlign.center,
                      style: TextStyle(color: Colors.white54, fontSize: 12.5, height: 1.5),
                    ),
                  )
                else
                  ..._history.map((item) {
                    final hh = item.timestamp.hour.toString().padLeft(2, '0');
                    final mm = item.timestamp.minute.toString().padLeft(2, '0');
                    final ss = item.timestamp.second.toString().padLeft(2, '0');
                    return Container(
                      margin: const EdgeInsets.only(bottom: 10),
                      decoration: BoxDecoration(
                        color: const Color(0xFF16161C),
                        borderRadius: BorderRadius.circular(18),
                        border: Border.all(color: Colors.white10),
                      ),
                      child: ListTile(
                        contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                        leading: ClipRRect(
                          borderRadius: BorderRadius.circular(12),
                          child: Image.memory(
                            item.originalBytes,
                            width: 50,
                            height: 50,
                            fit: BoxFit.cover,
                          ),
                        ),
                        title: Row(
                          children: [
                            Text(
                              item.label,
                              style: const TextStyle(
                                color: Colors.white,
                                fontWeight: FontWeight.w800,
                                fontSize: 14,
                              ),
                            ),
                            const SizedBox(width: 8),
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                              decoration: BoxDecoration(
                                color: Colors.white10,
                                borderRadius: BorderRadius.circular(99),
                              ),
                              child: Text(
                                item.modelType.displayName,
                                style: const TextStyle(
                                  color: Colors.white70,
                                  fontSize: 10,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                            ),
                          ],
                        ),
                        subtitle: Text(
                          '${item.confidence.toStringAsFixed(1)}% · ${item.latencyMs.toStringAsFixed(0)} ms · $hh:$mm:$ss',
                          style: const TextStyle(color: Colors.white54, fontSize: 12),
                        ),
                        trailing: Icon(
                          Icons.arrow_forward_ios_rounded,
                          size: 14,
                          color: item.meta.statusColor,
                        ),
                        onTap: () {
                          Navigator.pop(ctx);
                          setState(() {
                            _currentResult = item;
                            _selectedModel = item.modelType;
                            _screenIndex = 2;
                          });
                        },
                      ),
                    );
                  }),
              ],
            );
          },
        );
      },
    );
  }

  Widget _engineSpecTile({
    required String title,
    required String badge,
    required String acc,
    required String params,
    required bool active,
    required VoidCallback onTap,
  }) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(18),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 220),
        padding: const EdgeInsets.all(13),
        decoration: BoxDecoration(
          color: active ? const Color(0xFFDC2626).withValues(alpha: 0.16) : const Color(0xFF16161C),
          borderRadius: BorderRadius.circular(18),
          border: Border.all(
            color: active ? const Color(0xFFEF4444) : Colors.white12,
            width: active ? 1.5 : 1,
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(
                  badge,
                  style: TextStyle(
                    color: active ? const Color(0xFFFCA5A5) : Colors.white54,
                    fontSize: 10.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                if (active)
                  const Icon(Icons.check_circle_rounded, color: Color(0xFFEF4444), size: 15),
              ],
            ),
            const SizedBox(height: 4),
            Text(
              title,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 13.5,
                fontWeight: FontWeight.w900,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              'Acc $acc',
              style: const TextStyle(
                color: Color(0xFF34D399),
                fontSize: 12,
                fontWeight: FontWeight.w800,
              ),
            ),
            Text(
              params,
              style: const TextStyle(color: Colors.white54, fontSize: 10.5),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        children: [
          AnimatedSwitcher(
            duration: const Duration(milliseconds: 300),
            switchInCurve: Curves.easeOutCubic,
            switchOutCurve: Curves.easeInCubic,
            child: _screenIndex == 0
                ? _buildHeroScreen()
                : _screenIndex == 1
                    ? _buildScannerScreen()
                    : _buildResultScreen(),
          ),
          if (_isAnalyzing) _buildModernLoadingOverlay(),
        ],
      ),
    );
  }

  // =========================================================================
  // SCREEN 1: ULTRA-MODERN 3D HERO LANDING (Deep Volumetric Crimson + Glass)
  // =========================================================================
  Widget _buildHeroScreen() {
    return Container(
      key: const ValueKey('hero'),
      decoration: const BoxDecoration(
        gradient: RadialGradient(
          center: Alignment(0.0, -0.22),
          radius: 1.15,
          colors: [
            Color(0xFFC81E1E),
            Color(0xFF7F1D1D),
            Color(0xFF1A0608),
          ],
        ),
      ),
      child: Stack(
        children: [
          // Ambient modern glow orbs
          Positioned(
            top: -80,
            right: -60,
            child: Container(
              width: 240,
              height: 240,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: const Color(0xFFEF4444).withValues(alpha: 0.25),
              ),
            ),
          ),
          Positioned(
            bottom: 80,
            left: -70,
            child: Container(
              width: 220,
              height: 220,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: const Color(0xFF000000).withValues(alpha: 0.35),
              ),
            ),
          ),
          SafeArea(
            child: LayoutBuilder(
              builder: (context, constraints) {
                return SingleChildScrollView(
                  physics: const BouncingScrollPhysics(),
                  child: ConstrainedBox(
                    constraints: BoxConstraints(minHeight: constraints.maxHeight),
                    child: IntrinsicHeight(
                      child: Column(
                        children: [
                          // Top Header Bar with 3D mini logo + History button
                          Padding(
                            padding: const EdgeInsets.fromLTRB(20, 14, 20, 8),
                            child: Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                _glassContainer(
                                  borderRadius: 99,
                                  padding: const EdgeInsets.fromLTRB(6, 5, 13, 5),
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      ClipRRect(
                                        borderRadius: BorderRadius.circular(99),
                                        child: Image.asset(
                                          'assets/logo/app_logo_3d.png',
                                          width: 28,
                                          height: 28,
                                          fit: BoxFit.cover,
                                        ),
                                      ),
                                      const SizedBox(width: 8),
                                      const Text(
                                        'MEAT AI · v2.0',
                                        style: TextStyle(
                                          color: Colors.white,
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w800,
                                          letterSpacing: 1.0,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                _circleIconButton(
                                  icon: Icons.tune_rounded,
                                  bg: Colors.black.withValues(alpha: 0.36),
                                  badgeCount: _history.length,
                                  onTap: _openHistoryAndInfoSheet,
                                ),
                              ],
                            ),
                          ),
                          const Spacer(),
                          // Floating Glass Feature Badges
                          Wrap(
                            alignment: WrapAlignment.center,
                            spacing: 8,
                            runSpacing: 6,
                            children: [
                              _glassPill('★ 99.12% Acc'),
                              _glassPill('Dual AI Engine'),
                              _glassPill('100% Offline'),
                            ],
                          ),
                          const SizedBox(height: 18),
                          Text(
                            'FRESH MEAT',
                            style: TextStyle(
                              color: Colors.white.withValues(alpha: 0.84),
                              fontSize: 19,
                              fontWeight: FontWeight.w800,
                              letterSpacing: 5.0,
                            ),
                          ),
                          const Text(
                            'SCANNER',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 56,
                              fontWeight: FontWeight.w900,
                              height: 0.96,
                              letterSpacing: 1.8,
                              shadows: [
                                Shadow(
                                  color: Colors.black54,
                                  blurRadius: 28,
                                  offset: Offset(0, 12),
                                ),
                              ],
                            ),
                          ),
                          const SizedBox(height: 20),
                          // 3D Glossy Emblem Centerpiece with Ambient Halo
                          Stack(
                            alignment: Alignment.center,
                            children: [
                              Container(
                                width: 238,
                                height: 238,
                                decoration: BoxDecoration(
                                  borderRadius: BorderRadius.circular(62),
                                  border: Border.all(
                                    color: Colors.white.withValues(alpha: 0.24),
                                    width: 1.5,
                                  ),
                                  gradient: LinearGradient(
                                    begin: Alignment.topLeft,
                                    end: Alignment.bottomRight,
                                    colors: [
                                      Colors.white.withValues(alpha: 0.14),
                                      Colors.transparent,
                                    ],
                                  ),
                                ),
                              ),
                              Container(
                                width: 212,
                                height: 212,
                                decoration: BoxDecoration(
                                  borderRadius: BorderRadius.circular(52),
                                  border: Border.all(
                                    color: Colors.white.withValues(alpha: 0.72),
                                    width: 2.8,
                                  ),
                                  boxShadow: [
                                    BoxShadow(
                                      color: Colors.black.withValues(alpha: 0.58),
                                      blurRadius: 36,
                                      offset: const Offset(0, 20),
                                    ),
                                    BoxShadow(
                                      color: const Color(0xFFEF4444).withValues(alpha: 0.32),
                                      blurRadius: 28,
                                      spreadRadius: 2,
                                    ),
                                  ],
                                ),
                                child: ClipRRect(
                                  borderRadius: BorderRadius.circular(49),
                                  child: Image.asset(
                                    'assets/logo/app_logo_3d.png',
                                    fit: BoxFit.cover,
                                  ),
                                ),
                              ),
                              Positioned(
                                bottom: 2,
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                                  decoration: BoxDecoration(
                                    color: const Color(0xFF09090B),
                                    borderRadius: BorderRadius.circular(99),
                                    border: Border.all(color: Colors.white24),
                                    boxShadow: const [
                                      BoxShadow(color: Colors.black54, blurRadius: 14),
                                    ],
                                  ),
                                  child: const Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Icon(Icons.circle, color: Color(0xFF22C55E), size: 8.5),
                                      SizedBox(width: 6),
                                      Text(
                                        'MobileNetV2 + EfficientNetB0',
                                        style: TextStyle(
                                          color: Colors.white,
                                          fontSize: 11,
                                          fontWeight: FontWeight.w800,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 18),
                          Padding(
                            padding: const EdgeInsets.symmetric(horizontal: 30),
                            child: Text(
                              'Deteksi mutu daging Fresh, Half-Fresh, & Spoiled secara instan tanpa internet dengan pilihan dua arsitektur CNN & peta atensi CAM XAI.',
                              textAlign: TextAlign.center,
                              style: TextStyle(
                                color: Colors.white.withValues(alpha: 0.80),
                                fontSize: 12.5,
                                height: 1.48,
                              ),
                            ),
                          ),
                          const Spacer(),
                          Padding(
                            padding: const EdgeInsets.fromLTRB(22, 14, 22, 22),
                            child: Column(
                              children: [
                                SizedBox(
                                  width: double.infinity,
                                  height: 58,
                                  child: ElevatedButton(
                                    onPressed: () => setState(() => _screenIndex = 1),
                                    style: ElevatedButton.styleFrom(
                                      backgroundColor: Colors.white,
                                      foregroundColor: const Color(0xFF09090B),
                                      elevation: 14,
                                      shadowColor: Colors.black54,
                                      shape: const StadiumBorder(),
                                    ),
                                    child: Row(
                                      mainAxisAlignment: MainAxisAlignment.center,
                                      children: [
                                        const Text(
                                          'Mulai AI Scanner',
                                          style: TextStyle(
                                            fontSize: 16,
                                            fontWeight: FontWeight.w900,
                                            letterSpacing: 0.2,
                                          ),
                                        ),
                                        const SizedBox(width: 10),
                                        Container(
                                          padding: const EdgeInsets.all(6),
                                          decoration: const BoxDecoration(
                                            color: Color(0xFF09090B),
                                            shape: BoxShape.circle,
                                          ),
                                          child: const Icon(
                                            Icons.arrow_forward_rounded,
                                            color: Colors.white,
                                            size: 16,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                                const SizedBox(height: 10),
                                Row(
                                  children: [
                                    Expanded(
                                      child: SizedBox(
                                        height: 48,
                                        child: OutlinedButton.icon(
                                          onPressed: () => _pickImage(ImageSource.camera),
                                          style: OutlinedButton.styleFrom(
                                            foregroundColor: Colors.white,
                                            backgroundColor: Colors.black.withValues(alpha: 0.28),
                                            side: BorderSide(
                                              color: Colors.white.withValues(alpha: 0.28),
                                            ),
                                            shape: const StadiumBorder(),
                                          ),
                                          icon: const Icon(Icons.camera_alt_rounded, size: 17),
                                          label: const Text(
                                            'Kamera',
                                            style: TextStyle(
                                              fontSize: 13.5,
                                              fontWeight: FontWeight.w700,
                                            ),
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
                                            foregroundColor: Colors.white,
                                            backgroundColor: Colors.black.withValues(alpha: 0.28),
                                            side: BorderSide(
                                              color: Colors.white.withValues(alpha: 0.28),
                                            ),
                                            shape: const StadiumBorder(),
                                          ),
                                          icon: const Icon(Icons.photo_library_rounded, size: 17),
                                          label: const Text(
                                            'Galeri',
                                            style: TextStyle(
                                              fontSize: 13.5,
                                              fontWeight: FontWeight.w700,
                                            ),
                                          ),
                                        ),
                                      ),
                                    ),
                                  ],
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
        ],
      ),
    );
  }

  // =========================================================================
  // SCREEN 2: MODERN BENTO SCANNER (Crisp White + Model Switcher + Viewfinder)
  // =========================================================================
  Widget _buildScannerScreen() {
    return Container(
      key: const ValueKey('scanner'),
      color: const Color(0xFFF6F7F9),
      child: SafeArea(
        child: Column(
          children: [
            // Modern Top Navigation
            Padding(
              padding: const EdgeInsets.fromLTRB(18, 12, 18, 8),
              child: Row(
                children: [
                  _circleIconButton(
                    icon: Icons.arrow_back_ios_new_rounded,
                    bg: Colors.white,
                    iconColor: const Color(0xFF09090B),
                    borderColor: const Color(0xFFE5E7EB),
                    onTap: () => setState(() => _screenIndex = 0),
                  ),
                  const SizedBox(width: 12),
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'AI Inspection Studio',
                          style: TextStyle(
                            color: Color(0xFF09090B),
                            fontSize: 17,
                            fontWeight: FontWeight.w900,
                            letterSpacing: -0.3,
                          ),
                        ),
                        Text(
                          'Pilih model CNN & ambil foto daging',
                          style: TextStyle(color: Color(0xFF6B7280), fontSize: 11.5),
                        ),
                      ],
                    ),
                  ),
                  _circleIconButton(
                    icon: Icons.history_rounded,
                    bg: const Color(0xFF09090B),
                    badgeCount: _history.length,
                    onTap: _openHistoryAndInfoSheet,
                  ),
                ],
              ),
            ),

            Expanded(
              child: ListView(
                physics: const BouncingScrollPhysics(),
                padding: const EdgeInsets.fromLTRB(18, 6, 18, 24),
                children: [
                  // DUAL-MODEL SEGMENTED SWITCHER CARD
                  _buildModelSwitcherCard(darkSurface: false),
                  const SizedBox(height: 14),

                  // MODERN VIEWFINDER STAGE CARD
                  Container(
                    height: 295,
                    decoration: BoxDecoration(
                      color: Colors.white,
                      borderRadius: BorderRadius.circular(28),
                      border: Border.all(color: const Color(0xFFE5E7EB)),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.black.withValues(alpha: 0.05),
                          blurRadius: 24,
                          offset: const Offset(0, 12),
                        ),
                      ],
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(27),
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          if (_selectedBytes != null)
                            Image.memory(_selectedBytes!, fit: BoxFit.cover)
                          else
                            Container(
                              decoration: const BoxDecoration(
                                gradient: LinearGradient(
                                  begin: Alignment.topCenter,
                                  end: Alignment.bottomCenter,
                                  colors: [Color(0xFFFAFAFC), Color(0xFFF1F2F6)],
                                ),
                              ),
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Container(
                                    width: 72,
                                    height: 72,
                                    decoration: BoxDecoration(
                                      borderRadius: BorderRadius.circular(22),
                                      boxShadow: [
                                        BoxShadow(
                                          color: const Color(0xFFDC2626).withValues(alpha: 0.22),
                                          blurRadius: 18,
                                          offset: const Offset(0, 8),
                                        ),
                                      ],
                                    ),
                                    child: ClipRRect(
                                      borderRadius: BorderRadius.circular(22),
                                      child: Image.asset(
                                        'assets/logo/app_logo_3d.png',
                                        fit: BoxFit.cover,
                                      ),
                                    ),
                                  ),
                                  const SizedBox(height: 14),
                                  const Text(
                                    'Siap Memindai Daging',
                                    style: TextStyle(
                                      color: Color(0xFF111827),
                                      fontSize: 16,
                                      fontWeight: FontWeight.w900,
                                    ),
                                  ),
                                  const SizedBox(height: 4),
                                  const Padding(
                                    padding: EdgeInsets.symmetric(horizontal: 28),
                                    child: Text(
                                      'Gunakan Kamera HP, pilih foto dari Galeri, atau coba 3 sampel uji cepat di bawah.',
                                      textAlign: TextAlign.center,
                                      style: TextStyle(
                                        color: Color(0xFF6B7280),
                                        fontSize: 12,
                                        height: 1.45,
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            ),

                          // Pro Camera Viewfinder Corner Brackets
                          IgnorePointer(
                            child: CustomPaint(
                              painter: _ViewfinderBracketsPainter(
                                color: _selectedBytes != null
                                    ? Colors.white.withValues(alpha: 0.85)
                                    : const Color(0xFFDC2626).withValues(alpha: 0.35),
                              ),
                            ),
                          ),

                          // Top-Left Active Model Tag inside Preview
                          Positioned(
                            top: 14,
                            left: 14,
                            child: Container(
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                              decoration: BoxDecoration(
                                color: const Color(0xFF09090B).withValues(alpha: 0.80),
                                borderRadius: BorderRadius.circular(99),
                              ),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  const Icon(Icons.memory_rounded, color: Color(0xFF34D399), size: 13),
                                  const SizedBox(width: 5),
                                  Text(
                                    '${_selectedModel.displayName} · ${_selectedModel.accuracyText}',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontSize: 11,
                                      fontWeight: FontWeight.w700,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),

                          if (_selectedBytes != null)
                            Positioned(
                              top: 14,
                              right: 14,
                              child: InkWell(
                                onTap: () => setState(() {
                                  _selectedBytes = null;
                                  _selectedSampleKey = '';
                                }),
                                child: Container(
                                  padding: const EdgeInsets.all(7),
                                  decoration: BoxDecoration(
                                    color: Colors.black.withValues(alpha: 0.72),
                                    shape: BoxShape.circle,
                                  ),
                                  child: const Icon(Icons.close_rounded, color: Colors.white, size: 16),
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),

                  const SizedBox(height: 14),

                  // CAMERA & GALLERY MODERN BENTO BUTTONS
                  Row(
                    children: [
                      Expanded(
                        child: _actionTileButton(
                          icon: Icons.camera_alt_rounded,
                          title: 'Kamera HP',
                          subtitle: 'Potret langsung',
                          dark: true,
                          onTap: () => _pickImage(ImageSource.camera),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: _actionTileButton(
                          icon: Icons.photo_library_rounded,
                          title: 'Galeri Foto',
                          subtitle: 'Pilih gambar',
                          dark: false,
                          onTap: () => _pickImage(ImageSource.gallery),
                        ),
                      ),
                    ],
                  ),

                  const SizedBox(height: 18),

                  // QUICK DATASET TEST SAMPLES (With Mini Thumbnails!)
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text(
                        'SAMPEL DATASET CEPAT (DEMO)',
                        style: TextStyle(
                          color: Color(0xFF6B7280),
                          fontSize: 11,
                          fontWeight: FontWeight.w800,
                          letterSpacing: 1.0,
                        ),
                      ),
                      Text(
                        'Kaggle Test Set',
                        style: TextStyle(
                          color: Colors.grey.shade500,
                          fontSize: 11,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      Expanded(
                        child: _sampleThumbCard(
                          label: 'Fresh',
                          sampleKey: 'fresh',
                          assetPath: 'assets/samples/sample_fresh.jpg',
                          dotColor: const Color(0xFF16A34A),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _sampleThumbCard(
                          label: 'Half-Fresh',
                          sampleKey: 'half_fresh',
                          assetPath: 'assets/samples/sample_half_fresh.jpg',
                          dotColor: const Color(0xFFD97706),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _sampleThumbCard(
                          label: 'Spoiled',
                          sampleKey: 'spoiled',
                          assetPath: 'assets/samples/sample_spoiled.jpg',
                          dotColor: const Color(0xFFDC2626),
                        ),
                      ),
                    ],
                  ),

                  const SizedBox(height: 20),

                  // PRIMARY GRADIENT ANALYZE CTA
                  Container(
                    height: 58,
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(99),
                      gradient: LinearGradient(
                        colors: _selectedBytes != null
                            ? const [Color(0xFFDC2626), Color(0xFF991B1B)]
                            : [Colors.grey.shade400, Colors.grey.shade500],
                      ),
                      boxShadow: _selectedBytes != null
                          ? [
                              BoxShadow(
                                color: const Color(0xFFDC2626).withValues(alpha: 0.36),
                                blurRadius: 20,
                                offset: const Offset(0, 10),
                              ),
                            ]
                          : null,
                    ),
                    child: Material(
                      color: Colors.transparent,
                      child: InkWell(
                        onTap: _selectedBytes != null ? _analyzeSelectedImage : null,
                        borderRadius: BorderRadius.circular(99),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            const Icon(Icons.auto_awesome_rounded, color: Colors.white, size: 20),
                            const SizedBox(width: 9),
                            Text(
                              'Analisis dengan ${_selectedModel.displayName}',
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 15,
                                fontWeight: FontWeight.w900,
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
          ],
        ),
      ),
    );
  }

  // =========================================================================
  // SCREEN 3: EDITORIAL DIAGNOSIS SHEET (White Stage + Jet-Black Bento Sheet)
  // =========================================================================
  Widget _buildResultScreen() {
    final res = _currentResult;
    if (res == null) return _buildScannerScreen();

    return Container(
      key: const ValueKey('result'),
      color: const Color(0xFF09090B),
      child: Column(
        children: [
          // TOP CRISP WHITE INTERACTIVE PHOTO + CAM XAI STAGE
          Container(
            color: const Color(0xFFF6F7F9),
            child: SafeArea(
              bottom: false,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(18, 10, 18, 16),
                child: Column(
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        _circleIconButton(
                          icon: Icons.arrow_back_ios_new_rounded,
                          bg: const Color(0xFF09090B),
                          onTap: () => setState(() => _screenIndex = 1),
                        ),
                        // Original vs CAM XAI Floating Segmented Toggle
                        Container(
                          padding: const EdgeInsets.all(4),
                          decoration: BoxDecoration(
                            color: Colors.white,
                            borderRadius: BorderRadius.circular(99),
                            border: Border.all(color: const Color(0xFFE5E7EB)),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              _miniTogglePill(
                                label: 'Asli',
                                active: !_showHeatmap,
                                onTap: () => setState(() => _showHeatmap = false),
                              ),
                              _miniTogglePill(
                                label: 'CAM XAI',
                                active: _showHeatmap,
                                onTap: () => setState(() => _showHeatmap = true),
                              ),
                            ],
                          ),
                        ),
                        _circleIconButton(
                          icon: Icons.history_rounded,
                          bg: const Color(0xFFDC2626),
                          badgeCount: _history.length,
                          onTap: _openHistoryAndInfoSheet,
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    SizedBox(
                      height: 224,
                      width: double.infinity,
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(24),
                        child: Stack(
                          fit: StackFit.expand,
                          children: [
                            Image.memory(res.originalBytes, fit: BoxFit.cover),
                            if (_showHeatmap)
                              Opacity(
                                opacity: _heatmapOpacity,
                                child: Image.memory(res.heatmapPngBytes, fit: BoxFit.cover),
                              ),
                            if (_isSwitchingModel)
                              Container(
                                color: Colors.black54,
                                child: const Center(
                                  child: CircularProgressIndicator(color: Colors.white),
                                ),
                              ),
                            // Floating Bottom-Left Status Chip
                            Positioned(
                              bottom: 10,
                              left: 10,
                              child: Container(
                                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                                decoration: BoxDecoration(
                                  color: const Color(0xFF09090B).withValues(alpha: 0.84),
                                  borderRadius: BorderRadius.circular(99),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Icon(
                                      Icons.bolt_rounded,
                                      color: res.meta.statusColor,
                                      size: 14,
                                    ),
                                    const SizedBox(width: 4),
                                    Text(
                                      '${res.modelType.displayName} · ${res.latencyMs.toStringAsFixed(0)} ms',
                                      style: const TextStyle(
                                        color: Colors.white,
                                        fontSize: 11,
                                        fontWeight: FontWeight.w800,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                            if (_showHeatmap)
                              Positioned(
                                bottom: 10,
                                right: 10,
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                                  decoration: BoxDecoration(
                                    color: const Color(0xFF09090B).withValues(alpha: 0.84),
                                    borderRadius: BorderRadius.circular(99),
                                  ),
                                  child: Text(
                                    'XAI ${(_heatmapOpacity * 100).round()}%',
                                    style: const TextStyle(
                                      color: Color(0xFFFCA5A5),
                                      fontSize: 11,
                                      fontWeight: FontWeight.w800,
                                    ),
                                  ),
                                ),
                              ),
                          ],
                        ),
                      ),
                    ),
                    if (_showHeatmap) ...[
                      const SizedBox(height: 6),
                      Row(
                        children: [
                          const Text(
                            'Intensitas Heatmap CAM',
                            style: TextStyle(
                              color: Color(0xFF4B5563),
                              fontSize: 11.5,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          Expanded(
                            child: SliderTheme(
                              data: SliderTheme.of(context).copyWith(
                                trackHeight: 3.5,
                                thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7.5),
                              ),
                              child: Slider(
                                value: _heatmapOpacity,
                                min: 0.0,
                                max: 0.85,
                                activeColor: const Color(0xFFDC2626),
                                inactiveColor: const Color(0xFFD1D5DB),
                                onChanged: (v) => setState(() => _heatmapOpacity = v),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),

          // BOTTOM JET-BLACK (#09090B) ROUNDED BENTO DIAGNOSIS SHEET
          Expanded(
            child: Container(
              width: double.infinity,
              decoration: const BoxDecoration(
                color: Color(0xFF09090B),
                borderRadius: BorderRadius.vertical(top: Radius.circular(32)),
              ),
              child: ListView(
                physics: const BouncingScrollPhysics(),
                padding: const EdgeInsets.fromLTRB(20, 12, 20, 24),
                children: [
                  Center(
                    child: Container(
                      width: 42,
                      height: 4.5,
                      decoration: BoxDecoration(
                        color: Colors.white24,
                        borderRadius: BorderRadius.circular(99),
                      ),
                    ),
                  ),
                  const SizedBox(height: 14),

                  // LIVE MODEL COMPARISON SWITCHER RIGHT ON RESULT SHEET!
                  _buildModelSwitcherCard(
                    darkSurface: true,
                    onSelectOverride: _switchModelOnResult,
                  ),
                  const SizedBox(height: 16),

                  // Big Verdict Header + Confidence
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                              decoration: BoxDecoration(
                                color: res.meta.statusColor.withValues(alpha: 0.18),
                                borderRadius: BorderRadius.circular(99),
                                border: Border.all(
                                  color: res.meta.statusColor.withValues(alpha: 0.65),
                                ),
                              ),
                              child: Text(
                                res.meta.badgeText,
                                style: TextStyle(
                                  color: res.meta.statusColor,
                                  fontSize: 10.5,
                                  fontWeight: FontWeight.w900,
                                  letterSpacing: 0.7,
                                ),
                              ),
                            ),
                            const SizedBox(height: 8),
                            Text(
                              res.meta.title,
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 30,
                                fontWeight: FontWeight.w900,
                                height: 1.0,
                                letterSpacing: -0.5,
                              ),
                            ),
                            const SizedBox(height: 4),
                            Text(
                              res.meta.subtitle,
                              style: const TextStyle(color: Colors.white60, fontSize: 12.5),
                            ),
                          ],
                        ),
                      ),
                      Column(
                        crossAxisAlignment: CrossAxisAlignment.end,
                        children: [
                          Text(
                            '${res.confidence.toStringAsFixed(1)}%',
                            style: TextStyle(
                              color: res.meta.statusColor,
                              fontSize: 30,
                              fontWeight: FontWeight.w900,
                              height: 1.0,
                            ),
                          ),
                          const SizedBox(height: 4),
                          const Text(
                            'AI Confidence',
                            style: TextStyle(color: Colors.white54, fontSize: 11),
                          ),
                        ],
                      ),
                    ],
                  ),

                  const SizedBox(height: 14),

                  // Iconic White Feature Pills (Matching Reference Black Card Style!)
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: res.meta.tags.map((tag) {
                      return Container(
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                        decoration: BoxDecoration(
                          color: Colors.white,
                          borderRadius: BorderRadius.circular(99),
                        ),
                        child: Text(
                          tag,
                          style: const TextStyle(
                            color: Color(0xFF09090B),
                            fontSize: 11.5,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                      );
                    }).toList(),
                  ),

                  const SizedBox(height: 16),

                  // Bento Card: 3-Class Probability Distribution
                  Container(
                    padding: const EdgeInsets.all(15),
                    decoration: BoxDecoration(
                      color: const Color(0xFF141418),
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: Colors.white10),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            const Text(
                              'DISTRIBUSI PROBABILITAS KELAS',
                              style: TextStyle(
                                color: Colors.white54,
                                fontSize: 10.5,
                                fontWeight: FontWeight.w800,
                                letterSpacing: 0.9,
                              ),
                            ),
                            Text(
                              res.modelType.displayName,
                              style: const TextStyle(
                                color: Color(0xFF34D399),
                                fontSize: 11,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 12),
                        _probBar('Fresh', res.probabilities['Fresh'] ?? 0, const Color(0xFF22C55E)),
                        const SizedBox(height: 9),
                        _probBar(
                          'Half-Fresh',
                          res.probabilities['Half-Fresh'] ?? 0,
                          const Color(0xFFF59E0B),
                        ),
                        const SizedBox(height: 9),
                        _probBar('Spoiled', res.probabilities['Spoiled'] ?? 0, const Color(0xFFEF4444)),
                      ],
                    ),
                  ),

                  const SizedBox(height: 12),

                  // Bento Card: Biochemical & Food Safety Guidance
                  Container(
                    padding: const EdgeInsets.all(15),
                    decoration: BoxDecoration(
                      color: const Color(0xFF141418),
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: Colors.white10),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text(
                          'ANALISIS BIOKIMIA & KEAMANAN PANGAN',
                          style: TextStyle(
                            color: Colors.white54,
                            fontSize: 10.5,
                            fontWeight: FontWeight.w800,
                            letterSpacing: 0.9,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          res.meta.biochemical,
                          style: const TextStyle(color: Colors.white70, fontSize: 12.2, height: 1.48),
                        ),
                        const Padding(
                          padding: EdgeInsets.symmetric(vertical: 10),
                          child: Divider(color: Colors.white10, height: 1),
                        ),
                        Text(
                          res.meta.recommendation,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12.5,
                            fontWeight: FontWeight.w700,
                            height: 1.48,
                          ),
                        ),
                      ],
                    ),
                  ),

                  const SizedBox(height: 18),

                  // Bottom CTAs
                  Row(
                    children: [
                      Expanded(
                        child: SizedBox(
                          height: 52,
                          child: ElevatedButton.icon(
                            onPressed: () => setState(() => _screenIndex = 1),
                            style: ElevatedButton.styleFrom(
                              backgroundColor: const Color(0xFFDC2626),
                              foregroundColor: Colors.white,
                              shape: const StadiumBorder(),
                            ),
                            icon: const Icon(Icons.camera_alt_rounded, size: 19),
                            label: const Text(
                              'Scan Daging Lain',
                              style: TextStyle(fontSize: 14, fontWeight: FontWeight.w900),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  // =========================================================================
  // REUSABLE MODERN COMPONENTS
  // =========================================================================
  Widget _buildModelSwitcherCard({
    required bool darkSurface,
    Future<void> Function(MeatModelType)? onSelectOverride,
  }) {
    return Container(
      padding: const EdgeInsets.all(5),
      decoration: BoxDecoration(
        color: darkSurface ? const Color(0xFF141418) : Colors.white,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: darkSurface ? Colors.white12 : const Color(0xFFE5E7EB),
        ),
      ),
      child: Row(
        children: MeatModelType.values.map((model) {
          final isSelected = _selectedModel == model;
          return Expanded(
            child: GestureDetector(
              onTap: () {
                if (onSelectOverride != null) {
                  onSelectOverride(model);
                } else {
                  setState(() => _selectedModel = model);
                }
              },
              child: AnimatedContainer(
                duration: const Duration(milliseconds: 220),
                curve: Curves.easeOutCubic,
                padding: const EdgeInsets.symmetric(vertical: 10, horizontal: 10),
                decoration: BoxDecoration(
                  color: isSelected
                      ? (darkSurface ? const Color(0xFFDC2626) : const Color(0xFF09090B))
                      : Colors.transparent,
                  borderRadius: BorderRadius.circular(15),
                ),
                child: Column(
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        Icon(
                          model == MeatModelType.mobileNetV2
                              ? Icons.bolt_rounded
                              : Icons.workspace_premium_rounded,
                          size: 14,
                          color: isSelected
                              ? Colors.white
                              : (darkSurface ? Colors.white54 : const Color(0xFF6B7280)),
                        ),
                        const SizedBox(width: 4),
                        Text(
                          model.displayName,
                          style: TextStyle(
                            color: isSelected
                                ? Colors.white
                                : (darkSurface ? Colors.white70 : const Color(0xFF111827)),
                            fontSize: 12.5,
                            fontWeight: FontWeight.w900,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 2),
                    Text(
                      '${model.shortTag} · ${model.accuracyText}',
                      style: TextStyle(
                        color: isSelected
                            ? Colors.white.withValues(alpha: 0.85)
                            : (darkSurface ? Colors.white38 : const Color(0xFF6B7280)),
                        fontSize: 10,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _actionTileButton({
    required IconData icon,
    required String title,
    required String subtitle,
    required bool dark,
    required VoidCallback onTap,
  }) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(20),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 13),
        decoration: BoxDecoration(
          color: dark ? const Color(0xFF09090B) : Colors.white,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(
            color: dark ? const Color(0xFF09090B) : const Color(0xFFE5E7EB),
          ),
        ),
        child: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(9),
              decoration: BoxDecoration(
                color: dark ? Colors.white12 : const Color(0xFFF3F4F6),
                borderRadius: BorderRadius.circular(13),
              ),
              child: Icon(
                icon,
                size: 19,
                color: dark ? Colors.white : const Color(0xFF09090B),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    title,
                    style: TextStyle(
                      color: dark ? Colors.white : const Color(0xFF09090B),
                      fontSize: 13,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  Text(
                    subtitle,
                    style: TextStyle(
                      color: dark ? Colors.white60 : const Color(0xFF6B7280),
                      fontSize: 10.5,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _sampleThumbCard({
    required String label,
    required String sampleKey,
    required String assetPath,
    required Color dotColor,
  }) {
    final active = _selectedSampleKey == sampleKey;
    return GestureDetector(
      onTap: () => _loadSample(sampleKey, assetPath),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 200),
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 8),
        decoration: BoxDecoration(
          color: active ? const Color(0xFF09090B) : Colors.white,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(
            color: active ? const Color(0xFFDC2626) : const Color(0xFFE5E7EB),
            width: active ? 1.8 : 1,
          ),
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            ClipOval(
              child: Image.asset(assetPath, width: 22, height: 22, fit: BoxFit.cover),
            ),
            const SizedBox(width: 6),
            Flexible(
              child: Text(
                label,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: active ? Colors.white : const Color(0xFF111827),
                  fontSize: 11.5,
                  fontWeight: FontWeight.w800,
                ),
              ),
            ),
            const SizedBox(width: 4),
            Icon(Icons.circle, size: 6.5, color: dotColor),
          ],
        ),
      ),
    );
  }

  Widget _miniTogglePill({
    required String label,
    required bool active,
    required VoidCallback onTap,
  }) {
    return GestureDetector(
      onTap: onTap,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
        decoration: BoxDecoration(
          color: active ? const Color(0xFF09090B) : Colors.transparent,
          borderRadius: BorderRadius.circular(99),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: active ? Colors.white : const Color(0xFF4B5563),
            fontSize: 12,
            fontWeight: FontWeight.w800,
          ),
        ),
      ),
    );
  }

  Widget _probBar(String label, double pct, Color barColor) {
    return Column(
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(
              label,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 12.5,
                fontWeight: FontWeight.w700,
              ),
            ),
            Text(
              '${pct.toStringAsFixed(1)}%',
              style: TextStyle(
                color: barColor,
                fontSize: 12.5,
                fontWeight: FontWeight.w900,
              ),
            ),
          ],
        ),
        const SizedBox(height: 5),
        ClipRRect(
          borderRadius: BorderRadius.circular(99),
          child: LinearProgressIndicator(
            value: (pct / 100.0).clamp(0.0, 1.0),
            minHeight: 7.5,
            backgroundColor: Colors.white10,
            valueColor: AlwaysStoppedAnimation<Color>(barColor),
          ),
        ),
      ],
    );
  }

  Widget _glassContainer({
    required Widget child,
    required double borderRadius,
    required EdgeInsets padding,
  }) {
    return ClipRRect(
      borderRadius: BorderRadius.circular(borderRadius),
      child: BackdropFilter(
        filter: ImageFilter.blur(sigmaX: 12, sigmaY: 12),
        child: Container(
          padding: padding,
          decoration: BoxDecoration(
            color: Colors.white.withValues(alpha: 0.14),
            borderRadius: BorderRadius.circular(borderRadius),
            border: Border.all(color: Colors.white.withValues(alpha: 0.24)),
          ),
          child: child,
        ),
      ),
    );
  }

  Widget _glassPill(String text) {
    return _glassContainer(
      borderRadius: 99,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      child: Text(
        text,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 11.5,
          fontWeight: FontWeight.w800,
        ),
      ),
    );
  }

  Widget _circleIconButton({
    required IconData icon,
    required VoidCallback onTap,
    Color bg = const Color(0xFF09090B),
    Color iconColor = Colors.white,
    Color? borderColor,
    int badgeCount = 0,
  }) {
    return Stack(
      clipBehavior: Clip.none,
      children: [
        Material(
          color: bg,
          shape: CircleBorder(
            side: borderColor != null ? BorderSide(color: borderColor) : BorderSide.none,
          ),
          child: InkWell(
            onTap: onTap,
            customBorder: const CircleBorder(),
            child: SizedBox(
              width: 44,
              height: 44,
              child: Icon(icon, color: iconColor, size: 20),
            ),
          ),
        ),
        if (badgeCount > 0)
          Positioned(
            right: -2,
            top: -2,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 1.5),
              decoration: BoxDecoration(
                color: const Color(0xFFEF4444),
                borderRadius: BorderRadius.circular(99),
                border: Border.all(color: Colors.white, width: 1.5),
              ),
              child: Text(
                '$badgeCount',
                style: const TextStyle(
                  color: Colors.white,
                  fontSize: 10,
                  fontWeight: FontWeight.w900,
                ),
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildModernLoadingOverlay() {
    return Positioned.fill(
      child: BackdropFilter(
        filter: ImageFilter.blur(sigmaX: 8, sigmaY: 8),
        child: Container(
          color: Colors.black.withValues(alpha: 0.72),
          child: Center(
            child: Container(
              width: 265,
              padding: const EdgeInsets.all(22),
              decoration: BoxDecoration(
                color: const Color(0xFF141418),
                borderRadius: BorderRadius.circular(26),
                border: Border.all(color: Colors.white12),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  SizedBox(
                    width: 86,
                    height: 86,
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(24),
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          Image.asset('assets/logo/app_logo_3d.png', fit: BoxFit.cover),
                          AnimatedBuilder(
                            animation: _scanBeamCtrl,
                            builder: (_, __) {
                              return Align(
                                alignment: Alignment(0, -1 + (_scanBeamCtrl.value * 2)),
                                child: Container(
                                  height: 4,
                                  decoration: BoxDecoration(
                                    color: const Color(0xFF34D399),
                                    boxShadow: [
                                      BoxShadow(
                                        color: const Color(0xFF34D399).withValues(alpha: 0.9),
                                        blurRadius: 12,
                                        spreadRadius: 2,
                                      ),
                                    ],
                                  ),
                                ),
                              );
                            },
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  const Text(
                    'Memindai Kesegaran...',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 15,
                      fontWeight: FontWeight.w900,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    _statusMessage ?? 'Inferensi TFLite on-device',
                    textAlign: TextAlign.center,
                    style: const TextStyle(color: Colors.white60, fontSize: 12),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _ViewfinderBracketsPainter extends CustomPainter {
  final Color color;
  _ViewfinderBracketsPainter({required this.color});

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..strokeWidth = 3.0
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;

    const pad = 18.0;
    const len = 24.0;
    const r = 10.0;

    // Top-left
    canvas.drawPath(
      Path()
        ..moveTo(pad, pad + len)
        ..lineTo(pad, pad + r)
        ..quadraticBezierTo(pad, pad, pad + r, pad)
        ..lineTo(pad + len, pad),
      paint,
    );
    // Top-right
    canvas.drawPath(
      Path()
        ..moveTo(size.width - pad - len, pad)
        ..lineTo(size.width - pad - r, pad)
        ..quadraticBezierTo(size.width - pad, pad, size.width - pad, pad + r)
        ..lineTo(size.width - pad, pad + len),
      paint,
    );
    // Bottom-left
    canvas.drawPath(
      Path()
        ..moveTo(pad, size.height - pad - len)
        ..lineTo(pad, size.height - pad - r)
        ..quadraticBezierTo(pad, size.height - pad, pad + r, size.height - pad)
        ..lineTo(pad + len, size.height - pad),
      paint,
    );
    // Bottom-right
    canvas.drawPath(
      Path()
        ..moveTo(size.width - pad - len, size.height - pad)
        ..lineTo(size.width - pad - r, size.height - pad)
        ..quadraticBezierTo(
          size.width - pad,
          size.height - pad,
          size.width - pad,
          size.height - pad - r,
        )
        ..lineTo(size.width - pad, size.height - pad - len),
      paint,
    );
  }

  @override
  bool shouldRepaint(covariant _ViewfinderBracketsPainter oldDelegate) =>
      oldDelegate.color != color;
}
