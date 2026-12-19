import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:flutter_litert/flutter_litert.dart';

enum MeatModelType {
  mobileNetV2,
  efficientNetB0,
}

extension MeatModelMeta on MeatModelType {
  String get displayName => switch (this) {
        MeatModelType.mobileNetV2 => 'MobileNetV2',
        MeatModelType.efficientNetB0 => 'EfficientNetB0',
      };

  String get shortTag => switch (this) {
        MeatModelType.mobileNetV2 => 'Fast Edge',
        MeatModelType.efficientNetB0 => '99.12% Best',
      };

  String get subtitle => switch (this) {
        MeatModelType.mobileNetV2 => '2.62M params · 4.95 MB · Super Cepat',
        MeatModelType.efficientNetB0 => '4.41M params · 8.5 MB · Akurasi Tertinggi',
      };

  String get accuracyText => switch (this) {
        MeatModelType.mobileNetV2 => '98.24%',
        MeatModelType.efficientNetB0 => '99.12%',
      };

  String get paramsText => switch (this) {
        MeatModelType.mobileNetV2 => '2.62M',
        MeatModelType.efficientNetB0 => '4.41M',
      };

  String get assetPath => switch (this) {
        MeatModelType.mobileNetV2 => 'assets/models/meat_freshness_mobilenetv2.tflite',
        MeatModelType.efficientNetB0 => 'assets/models/meat_freshness_efficientnetb0.tflite',
      };

  /// MobileNetV2 expects [-1.0, 1.0]; EfficientNetB0 has built-in rescaling expecting [0.0, 255.0].
  bool get normalizeMinusOneToOne => this == MeatModelType.mobileNetV2;
}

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
  final MeatModelType modelType;
  final String label;
  final double confidence;
  final Map<String, double> probabilities;
  final double latencyMs;
  final Uint8List rawInputBytes;
  final Uint8List originalBytes;
  final Uint8List heatmapPngBytes;
  final DiagnosisMeta meta;
  final DateTime timestamp;

  ScanResult({
    required this.modelType,
    required this.label,
    required this.confidence,
    required this.probabilities,
    required this.latencyMs,
    required this.rawInputBytes,
    required this.originalBytes,
    required this.heatmapPngBytes,
    required this.meta,
    required this.timestamp,
  });
}

class _LoadedEngine {
  final Interpreter interpreter;
  final int probsOutIdx;
  final int camOutIdx;

  _LoadedEngine({
    required this.interpreter,
    required this.probsOutIdx,
    required this.camOutIdx,
  });
}

class MeatClassifier {
  static const List<String> classes = ['Fresh', 'Half-Fresh', 'Spoiled'];

  static const Map<String, DiagnosisMeta> diagnosisMap = {
    'Fresh': DiagnosisMeta(
      title: 'FRESH MEAT',
      subtitle: 'Optimal Quality · Safe to Consume',
      badgeText: 'GRADE A · SAFE',
      statusColor: Color(0xFF16A34A),
      tags: ['Oxymyoglobin Active', 'Firm White Marbling', 'Low Microbial Risk'],
      biochemical:
          'Dominasi pigmen oxymyoglobin (Fe2+ teroksigenasi) menghasilkan warna merah cerah segar dengan struktur lemak marbling putih bersih dan padat.',
      recommendation:
          'Daging sangat layak dikonsumsi. Simpan di chiller (0–4°C) untuk 1–2 hari atau bekukan di freezer (-18°C) untuk penyimpanan jangka panjang.',
    ),
    'Half-Fresh': DiagnosisMeta(
      title: 'HALF-FRESH',
      subtitle: 'Transitional Stage · Cook Immediately',
      badgeText: 'WARNING · TRANSITION',
      statusColor: Color(0xFFD97706),
      tags: ['Early Oxidation', 'Dull Pink Tone', 'Cook Thoroughly'],
      biochemical:
          'Fase transisi awal degradasi: sebagian oxymyoglobin mulai teroksidasi menjadi metmyoglobin sehingga warna tampak memudar/kusam.',
      recommendation:
          'Segera olah dan masak hingga matang sempurna (suhu internal ≥75°C). Periksa aroma sebelum dimasak dan jangan disimpan ulang di suhu ruang.',
    ),
    'Spoiled': DiagnosisMeta(
      title: 'SPOILED MEAT',
      subtitle: 'Degraded Quality · Do Not Consume',
      badgeText: 'DANGER · REJECT',
      statusColor: Color(0xFFDC2626),
      tags: ['Metmyoglobin Dominant', 'Lipid Breakdown', 'Foodborne Risk'],
      biochemical:
          'Oksidasi lanjut menjadi metmyoglobin (Fe3+) disertai dekomposisi enzimatik dan pertumbuhan bakteri pembusuk memicu warna kecokelatan/keabu-abuan.',
      recommendation:
          'TIDAK LAYAK KONSUMSI. Berisiko tinggi memicu keracunan pangan (Salmonella / E. coli). Segera pisahkan dan buang secara higienis.',
    ),
  };

  final Map<MeatModelType, _LoadedEngine> _engines = {};
  final Map<MeatModelType, Future<_LoadedEngine>> _pendingLoads = {};
  bool _isBusy = false;

  bool isLoaded(MeatModelType type) => _engines.containsKey(type);

  Future<_LoadedEngine> loadModel(MeatModelType type) async {
    final existing = _engines[type];
    if (existing != null) return existing;

    final pending = _pendingLoads[type];
    if (pending != null) return pending;

    final loadFuture = _createEngine(type);
    _pendingLoads[type] = loadFuture;
    try {
      final engine = await loadFuture;
      _engines[type] = engine;
      return engine;
    } finally {
      _pendingLoads.remove(type);
    }
  }

  Future<_LoadedEngine> _createEngine(MeatModelType type) async {
    Interpreter interpreter;
    try {
      final options = InterpreterOptions()..threads = 2;
      interpreter = await Interpreter.fromAsset(
        type.assetPath,
        options: options,
      );
    } catch (_) {
      // Safe fallback to single-threaded default options if multi-thread init fails
      interpreter = await Interpreter.fromAsset(type.assetPath);
    }

    int probsOutIdx = -1;
    int camOutIdx = -1;
    final outTensors = interpreter.getOutputTensors();
    for (int i = 0; i < outTensors.length; i++) {
      final shape = outTensors[i].shape;
      if (shape.length == 2 && shape[1] == 3) {
        probsOutIdx = i;
      } else if (shape.length == 3 && shape[1] == 7 && shape[2] == 7) {
        camOutIdx = i;
      }
    }

    if (probsOutIdx < 0 || camOutIdx < 0) {
      interpreter.close();
      throw Exception(
        'Struktur output tensor ${type.displayName} tidak valid (probs=$probsOutIdx, cam=$camOutIdx).',
      );
    }

    return _LoadedEngine(
      interpreter: interpreter,
      probsOutIdx: probsOutIdx,
      camOutIdx: camOutIdx,
    );
  }

  void dispose() {
    for (final engine in _engines.values) {
      engine.interpreter.close();
    }
    _engines.clear();
  }

  Future<ScanResult> classifyBytes(
    Uint8List rawBytes, {
    required MeatModelType modelType,
  }) async {
    if (_isBusy) {
      throw Exception('AI sedang memproses gambar sebelumnya, tunggu sebentar.');
    }
    _isBusy = true;
    try {
      final engine = await loadModel(modelType);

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

      // Model-specific preprocessing:
      // MobileNetV2 -> [-1.0, 1.0] | EfficientNetB0 -> [0.0, 255.0]
      final inputBuffer = Float32List(1 * 224 * 224 * 3);
      int ptr = 0;
      final normMinusOne = modelType.normalizeMinusOneToOne;
      for (int y = 0; y < 224; y++) {
        for (int x = 0; x < 224; x++) {
          final px = modelImg.getPixel(x, y);
          if (normMinusOne) {
            inputBuffer[ptr++] = (px.r / 127.5) - 1.0;
            inputBuffer[ptr++] = (px.g / 127.5) - 1.0;
            inputBuffer[ptr++] = (px.b / 127.5) - 1.0;
          } else {
            inputBuffer[ptr++] = px.r.toDouble();
            inputBuffer[ptr++] = px.g.toDouble();
            inputBuffer[ptr++] = px.b.toDouble();
          }
        }
      }

      final inputReshaped = inputBuffer.reshape([1, 224, 224, 3]);
      final probsOut = List.generate(1, (_) => List<double>.filled(3, 0.0));
      final camOut = List.generate(
        1,
        (_) => List.generate(7, (_) => List<double>.filled(7, 0.0)),
      );

      final Map<int, Object> outputs = {
        engine.probsOutIdx: probsOut,
        engine.camOutIdx: camOut,
      };

      final sw = Stopwatch()..start();
      engine.interpreter.runForMultipleInputs([inputReshaped], outputs);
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
        modelType: modelType,
        label: label,
        confidence: confidence,
        probabilities: probMap,
        latencyMs: sw.elapsedMicroseconds / 1000.0,
        rawInputBytes: rawBytes,
        originalBytes: previewJpg,
        heatmapPngBytes: heatmapBytes,
        meta: diagnosisMap[label]!,
        timestamp: DateTime.now(),
      );
    } finally {
      _isBusy = false;
    }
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
