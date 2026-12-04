import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/pages/alphabet_library_page.dart';

void main() {
  testWidgets('shows ASL sign cards for the start and end of the alphabet', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const MaterialApp(home: AlphabetLibraryPage()));

    expect(find.text('A'), findsOneWidget);
    expect(find.bySemanticsLabel('ASL sign for A'), findsOneWidget);

    await tester.drag(find.byType(GridView), const Offset(0, -1200));
    await tester.pumpAndSettle();

    expect(find.text('Z'), findsOneWidget);
    expect(find.bySemanticsLabel('ASL sign for Z'), findsOneWidget);
  });
}
