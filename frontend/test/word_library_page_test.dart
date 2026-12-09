import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/pages/alphabet_library_page.dart';
import 'package:frontend/pages/word_library_page.dart';

Future<void> _openWordsTab(WidgetTester tester) async {
  await tester.pumpWidget(const MaterialApp(home: AlphabetLibraryPage()));
  await tester.tap(find.byKey(const ValueKey('cookbook-tab-words')));
  await tester.pumpAndSettle();
}

void main() {
  testWidgets('the cookbook has a Letters tab and a Words tab', (
    tester,
  ) async {
    await tester.pumpWidget(const MaterialApp(home: AlphabetLibraryPage()));

    expect(find.text('Letters'), findsOneWidget);
    expect(find.text('Words'), findsOneWidget);
    expect(find.text('Explore the alphabet'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('cookbook-tab-words')));
    await tester.pumpAndSettle();

    expect(find.byType(WordLibraryView), findsOneWidget);
    expect(find.text('Always'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('cookbook-tab-letters')));
    await tester.pumpAndSettle();

    expect(find.text('Explore the alphabet'), findsOneWidget);
  });

  testWidgets('search narrows the words', (tester) async {
    await _openWordsTab(tester);

    await tester.enterText(find.byType(TextField), 'thank');
    await tester.pump();

    expect(find.text('Thank you'), findsOneWidget);
    expect(find.text('Always'), findsNothing);

    await tester.enterText(find.byType(TextField), 'zzz');
    await tester.pump();

    expect(find.text('No word matches "zzz".'), findsOneWidget);
  });

  testWidgets('a word with several signs says so', (tester) async {
    await _openWordsTab(tester);

    await tester.enterText(find.byType(TextField), 'bed');
    await tester.pump();

    expect(find.text('Bed'), findsOneWidget);
    expect(find.text('2 ways to sign it'), findsOneWidget);
  });
}
