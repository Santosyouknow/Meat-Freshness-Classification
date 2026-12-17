import 'package:flutter_test/flutter_test.dart';
import 'package:fresh_meat_scanner/main.dart';

void main() {
  testWidgets('FreshMeatScannerApp renders hero screen', (WidgetTester tester) async {
    await tester.pumpWidget(const FreshMeatScannerApp());
    expect(find.text('SCANNER'), findsOneWidget);
  });
}
