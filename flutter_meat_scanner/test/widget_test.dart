import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:fresh_meat_scanner/main.dart';

void main() {
  testWidgets('FreshMeatScannerApp v2 renders hero and dual-model scanner switcher', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const FreshMeatScannerApp());
    expect(find.text('SCANNER'), findsOneWidget);
    expect(find.text('Mulai AI Scanner'), findsOneWidget);

    await tester.ensureVisible(find.text('Mulai AI Scanner'));
    await tester.tap(find.text('Mulai AI Scanner'));
    await tester.pump(const Duration(milliseconds: 400));

    expect(find.text('MobileNetV2'), findsOneWidget);
    expect(find.text('EfficientNetB0'), findsOneWidget);

    await tester.tap(find.text('EfficientNetB0'));
    await tester.pump(const Duration(milliseconds: 300));

    await tester.scrollUntilVisible(
      find.text('Analisis dengan EfficientNetB0'),
      150,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.text('Analisis dengan EfficientNetB0'), findsOneWidget);
  });
}
