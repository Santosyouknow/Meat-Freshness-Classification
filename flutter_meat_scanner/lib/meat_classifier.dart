import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:flutter_litert/flutter_litert.dart';

class DiagnosisMeta {
  final String title;
  final String subtitle;
  final String badgeText;
  final Color statusColor;
  final List<String> tags;
  final String biochemical;
  final String recommendation;

  const DiagnosisMeta({
    required this.title,
    required this.subtitle,
    required this.badgeText,
    required this.statusColor,
    required this.tags,
    required this.biochemical,
    required this.recommendation,
  });
}

class ScanResult {
  final String label;
  final double confidence;
  final Map<String, double> probabilities;
  final double latencyMs;
  final Uint8List originalBytes;
  final Uint8List heatmapPngBytes;
  final DiagnosisMeta meta;
  final DateTime timestamp;

  ScanResult({
    required this.label,
    required this.confidence,
    required this.probabilities,
    required this.latencyMs,
    required this.originalBytes,
    required this.heatmapPngBytes,
    required this.meta,
    required this.timestamp,
  });
}

class MeatClassifier {
  static const List<String> classes = ['Fresh', 'Half-Fresh', 'Spoiled'];

  static const Map<String, DiagnosisMeta> diagnosisMap = {
    'Fresh': DiagnosisMeta(
      title: 'FRESH MEAT',
      subtitle: 'Optimal Quality • Safe to Consume',
      badgeText: 'GRADE A • SAFE',
      statusColor: Color(0xFF16A34A),
      tags: ['Oxymyoglobin Active', 'Firm White Marbling', 'Low Microbial Risk'],
      biochemical:
          'Dominasi pigmen oxymyoglobin (Fe2+ teroksigenasi) menghasilkan warna merah cerah segar dengan struktur lemak marbling putih bersih dan padat.',
      recommendation:
          'Daging sangat layak dikonsumsi. Simpan di chiller (0–4°C) untuk 1–2 hari atau bekukan di freezer (-18°C) untuk penyimpanan jangka panjang.',
    ),
    'Half-Fresh': DiagnosisMeta(
      title: 'HALF-FRESH',
      subtitle: 'Transitional Stage • Cook Immediately',
      badgeText: 'WARNING • TRANSITION',
      statusColor: Color(0xFFD97706),
      tags: ['Early Oxidation', 'Dull Pink Tone', 'Cook Thoroughly'],
      biochemical:
          'Fase transisi awal degradasi: sebagian oxymyoglobin mulai teroksidasi menjadi metmyoglobin sehingga warna tampak memudar/kusam.',
      recommendation:
          'Segera olah dan masak hingga matang sempurna (suhu internal ≥75°C). Periksa aroma sebelum dimasak dan jangan disimpan ulang di suhu ruang.',
    ),
    'Spoiled': DiagnosisMeta(
      title: 'SPOILED MEAT',
      subtitle: 'Degraded Quality • Do Not Consume',
      badgeText: 'DANGER • REJECT',
      statusColor: Color(0xFFDC2626),
      tags: ['Metmyoglobin Dominant', 'Lipid Breakdown', 'Foodborne Risk'],
      biochemical:
          'Oksidasi lanjut menjadi metmyoglobin (Fe3+) disertai dekomposisi enzimatik dan pertumbuhan bakteri pembusuk memicu warna kecokelatan/keabu-abuan.',
      recommendation:
          'TIDAK LAYAK KONSUMSI. Berisiko tinggi memicu keracunan pangan (Salmonella / E. coli). Segera pisahkan dan buang secara higienis.',
    ),
  };

  Interpreter? _interpreter;
  int _probsOutIdx = 1;
  int _camOutIdx = 0;

  bool get isLoaded => _interpreter != null;

  Future<void> init() async {
    if (_interpreter != null) return;
    final options = InterpreterOptions()..threads = 4;
    _interpreter = await Interpreter.fromAsset(
      'assets/models/meat_freshness_mobilenetv2.tflite',
      options: options,
    );

    final outTensors = _interpreter!.getOutputTensors();
    for (int i = 0; i < outTensors.length; i++) {
      final shape = outTensors[i].shape;
      if (shape.length == 2 && shape[1] == 3) {
        _probsOutIdx = i;
      } else if (shape.length == 3 && shape[1] == 7 && shape[2] == 7) {
        _camOutIdx = i;
      }
    }
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }

  Future<ScanResult> classifyBytes(Uint8List rawBytes) async {
    await init();

    final decoded = img.decodeImage(rawBytes);
    if (decoded == null) {
      throw Exception('Gagal membaca format gambar.');
    }

    // Correct EXIF camera rotation automatically
    final oriented = img.bakeOrientation(decoded);

    // Center-crop square for clean visual framing + 224x224 resize
    final minSide = math.min(oriented.width, oriented.height);
    final cropX = (oriented.width - minSide) ~/ 2;
    final cropY = (oriented.height - minSide) ~/ 2;
    final cropped = img.copyCrop(
      oriented,
      x: cropX,
      y: cropY,
      width: minSide,
      height: minSide,
    );

    final previewImg = img.copyResize(cropped, width: 448, height: 448);
    final modelImg = img.copyResize(
      cropped,
      width: 224,
      height: 224,
      interpolation: img.Interpolation.average,
    );

    // MobileNetV2 preprocessing: float32 in [-1.0, 1.0]
    final inputBuffer = Float32List(1 * 224 * 224 * 3);
    int ptr = 0;
    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final px = modelImg.getPixel(x, y);
        inputBuffer[ptr++] = (px.r / 127.5) - 1.0;
        inputBuffer[ptr++] = (px.g / 127.5) - 1.0;
        inputBuffer[ptr++] = (px.b / 127.5) - 1.0;
      }
    }

    final inputReshaped = inputBuffer.reshape([1, 224, 224, 3]);
    final probsOut = List.generate(1, (_) => List<double>.filled(3, 0.0));
    final camOut = List.generate(
      1,
      (_) => List.generate(7, (_) => List<double>.filled(7, 0.0)),
    );

    final Map<int, Object> outputs = {
      _probsOutIdx: probsOut,
      _camOutIdx: camOut,
    };

    final sw = Stopwatch()..start();
    _interpreter!.runForMultipleInputs([inputReshaped], outputs);
    sw.stop();

    final probs = probsOut[0];
    int bestIdx = 0;
    for (int i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }

    final label = classes[bestIdx];
    final confidence = probs[bestIdx] * 100.0;
    final probMap = <String, double>{
      for (int i = 0; i < classes.length; i++) classes[i]: probs[i] * 100.0,
    };

    final heatmapBytes = _renderJetHeatmapPng(camOut[0], size: 224);
    final previewJpg = Uint8List.fromList(img.encodeJpg(previewImg, quality: 90));

    return ScanResult(
      label: label,
      confidence: confidence,
      probabilities: probMap,
      latencyMs: sw.elapsedMicroseconds / 1000.0,
      originalBytes: previewJpg,
      heatmapPngBytes: heatmapBytes,
      meta: diagnosisMap[label]!,
      timestamp: DateTime.now(),
    );
  }

  /// Bilinearly upsamples the 7x7 spatial activation map and maps to JET colormap.
  Uint8List _renderJetHeatmapPng(List<List<double>> grid, {int size = 224}) {
    double minVal = double.infinity;
    double maxVal = double.negativeInfinity;
    for (final row in grid) {
      for (final v in row) {
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    }
    final span = (maxVal - minVal).abs() < 1e-8 ? 1.0 : (maxVal - minVal);

    final out = img.Image(width: size, height: size);
    for (int y = 0; y < size; y++) {
      final gy = (y / (size - 1)) * 6.0;
      final y0 = gy.floor().clamp(0, 6);
      final y1 = (y0 + 1).clamp(0, 6);
      final fy = gy - y0;
      for (int x = 0; x < size; x++) {
        final gx = (x / (size - 1)) * 6.0;
        final x0 = gx.floor().clamp(0, 6);
        final x1 = (x0 + 1).clamp(0, 6);
        final fx = gx - x0;

        final v00 = grid[y0][x0];
        final v10 = grid[y0][x1];
        final v01 = grid[y1][x0];
        final v11 = grid[y1][x1];
        final top = v00 * (1 - fx) + v10 * fx;
        final bot = v01 * (1 - fx) + v11 * fx;
        final raw = top * (1 - fy) + bot * fy;
        final t = ((raw - minVal) / span).clamp(0.0, 1.0);

        // Classic OpenCV JET colormap
        final r = ((1.5 - (4.0 * t - 3.0).abs()).clamp(0.0, 1.0) * 255).round();
        final g = ((1.5 - (4.0 * t - 2.0).abs()).clamp(0.0, 1.0) * 255).round();
        final b = ((1.5 - (4.0 * t - 1.0).abs()).clamp(0.0, 1.0) * 255).round();
        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return Uint8List.fromList(img.encodePng(out));
  }
}
