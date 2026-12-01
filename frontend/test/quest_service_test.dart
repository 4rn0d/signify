import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/services/quest_service.dart';

void main() {
  test('daily quest rotation has three unique quests and changes each day', () {
    final firstDay = DateTime(2026, 12, 1);
    final first = QuestService.dailyQuestIdsForDate(firstDay);
    final next = QuestService.dailyQuestIdsForDate(
      firstDay.add(const Duration(days: 1)),
    );

    expect(first, hasLength(3));
    expect(first.toSet(), hasLength(3));
    expect(next, hasLength(3));
    expect(next.toSet(), hasLength(3));
    expect(first.toSet().intersection(next.toSet()), isEmpty);
  });

  test('daily rotation eventually uses the full quest pool', () {
    final start = DateTime(2026, 12, 1);
    final quests = <String>{
      for (var day = 0; day < 10; day++)
        ...QuestService.dailyQuestIdsForDate(start.add(Duration(days: day))),
    };

    expect(quests, hasLength(10));
    expect(quests, contains('tasks_10'));
  });
}
