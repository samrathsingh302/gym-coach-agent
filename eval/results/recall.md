## recall@5 — set questions-20 — 2026-12-31

command: `uv run python eval/recall.py --set eval/questions-20.jsonl --k 5 --compare-rerank`
date: 2026-12-31

recall@5 (set questions-20, n=18, rerank off) = 0.60
recall@5 (set questions-20, n=18, rerank on) = 0.77 (rerank applied on 11 of 18, not applicable on 7)
skipped (no gold ids, not scored): q08, q20

Printed by the command above, with one change: `[removed-1]` and `[removed-2]` in the two q12 rows stand for two session IDs from my private log. No score is affected.

misses (rerank off): 11 of 18
- q09: recall 0.33; gold not in top 5: doi:10.7717/peerj.5020#2, doi:10.7717/peerj.5020#16; top 5: doi:10.7717/peerj.5020#7, doi:10.1186/s40798-018-0149-9#28, doi:10.1186/s40798-018-0149-9#55, doi:10.7717/peerj.5020#17, doi:10.7717/peerj.5020#19
- q10: recall 0.20; gold not in top 5: doi:10.1186/s40798-023-00554-y#2, doi:10.1186/s40798-023-00554-y#3, doi:10.1186/s40798-023-00554-y#33, doi:10.1186/s40798-023-00554-y#54; top 5: doi:10.3390/ijerph17197339#8, doi:10.5114/jhk/188366#9, doi:10.1186/s40798-023-00554-y#31, doi:10.5114/jhk/188366#22, doi:10.3390/ijerph17197339#10
- q11: recall 0.50; gold not in top 5: doi:10.7717/peerj.3695#23; top 5: doi:10.7717/peerj.3695#1, doi:10.7717/peerj.3695#6, doi:10.7717/peerj.3695#24, doi:10.7717/peerj.3695#5, doi:10.3389/fphys.2019.00013#14
- q12: recall 0.20; gold not in top 5: doi:10.7717/peerj.16777#3, doi:10.7717/peerj.16777#26, doi:10.7717/peerj.16777#32, doi:10.7717/peerj.16777#33; top 5: hevy:[removed-1], hevy:[removed-2], hevy:8759e4ec-3ec7-457c-9ecd-564412aa49be, doi:10.7717/peerj.16777#46, doi:10.7717/peerj.16777#34
- q13: recall 0.33; gold not in top 5: doi:10.1371/journal.pone.0226989#16, doi:10.1371/journal.pone.0226989#22; top 5: doi:10.1371/journal.pone.0226989#5, doi:10.1371/journal.pone.0226989#26, doi:10.1371/journal.pone.0226989#1, doi:10.1371/journal.pone.0226989#2, doi:10.1371/journal.pone.0226989#21
- q14: recall 0.00; gold not in top 5: doi:10.1186/s12970-018-0215-1#3, doi:10.1186/s12970-018-0215-1#18; top 5: doi:10.1186/s12970-018-0215-1#17, doi:10.1186/s12970-018-0215-1#4, doi:10.1186/s12970-017-0177-8#46, doi:10.1186/s12970-018-0215-1#2, doi:10.1186/s12970-018-0215-1#5
- q15: recall 0.20; gold not in top 5: doi:10.3389/fphys.2025.1611468#2, doi:10.3389/fphys.2025.1611468#23, doi:10.3389/fphys.2025.1611468#25, doi:10.3389/fphys.2025.1611468#26; top 5: hevy:79e3ea43-2827-4a27-a491-8d267110390a, doi:10.3389/fphys.2025.1611468#1, doi:10.3389/fphys.2025.1611468#30, doi:10.3389/fphys.2025.1611468#8, doi:10.3389/fphys.2025.1611468#7
- q16: recall 0.40; gold not in top 5: doi:10.3390/ijerph17197339#1, doi:10.3390/ijerph17197339#17, doi:10.3390/ijerph17197339#19; top 5: hevy:febe2d29-60b9-4dc0-8646-66c20bf9dc6e, doi:10.3390/ijerph17197339#4, doi:10.3390/ijerph17197339#20, doi:10.3390/ijerph17197339#5, doi:10.3390/ijerph17197339#24
- q17: recall 0.40; gold not in top 5: doi:10.7717/peerj.14142#3, doi:10.7717/peerj.14142#28, doi:10.7717/peerj.14142#35; top 5: hevy:7069ebc9-3d1c-481c-a2fc-50ae0ae7906c, doi:10.7717/peerj.14142#39, doi:10.7717/peerj.14142#7, doi:10.7717/peerj.14142#1, doi:10.7717/peerj.14142#6
- q18: recall 0.75; gold not in top 5: doi:10.3389/fspor.2024.1429789#36; top 5: hevy:e8163c23-e5c3-4140-8a6a-351a4b4a7550, doi:10.3389/fspor.2024.1429789#40, doi:10.3389/fspor.2024.1429789#6, doi:10.3389/fspor.2024.1429789#1, doi:10.3389/fspor.2024.1429789#3
- q19: recall 0.50; gold not in top 5: doi:10.1186/s40798-023-00633-0#28, doi:10.1186/s40798-023-00633-0#35; top 5: hevy:41807ac5-b4a6-4e96-91f7-f6d7380f044d, doi:10.1186/s40798-023-00633-0#34, doi:10.1186/s40798-023-00633-0#29, doi:10.1186/s40798-023-00633-0#27, doi:10.1186/s40798-023-00633-0#25

misses (rerank on): 10 of 18
- q09: recall 0.67; gold not in top 5: doi:10.7717/peerj.5020#16; top 5: doi:10.7717/peerj.5020#2, doi:10.7717/peerj.5020#17, doi:10.7717/peerj.5020#13, doi:10.1186/s40798-018-0149-9#54, doi:10.1007/s40279-021-01460-7#4
- q10: recall 0.60; gold not in top 5: doi:10.1186/s40798-023-00554-y#3, doi:10.1186/s40798-023-00554-y#33; top 5: doi:10.1186/s40798-023-00554-y#31, doi:10.1186/s40798-023-00554-y#2, doi:10.1186/s40798-023-00554-y#54, doi:10.1186/s40798-023-00554-y#38, doi:10.3390/ijerph17197339#8
- q12: recall 0.40; gold not in top 5: doi:10.7717/peerj.16777#3, doi:10.7717/peerj.16777#26, doi:10.7717/peerj.16777#32; top 5: hevy:[removed-1], hevy:[removed-2], hevy:8759e4ec-3ec7-457c-9ecd-564412aa49be, doi:10.7717/peerj.16777#46, doi:10.7717/peerj.16777#33
- q13: recall 0.67; gold not in top 5: doi:10.1371/journal.pone.0226989#16; top 5: doi:10.1371/journal.pone.0226989#2, doi:10.1371/journal.pone.0226989#22, doi:10.1371/journal.pone.0226989#26, doi:10.1371/journal.pone.0226989#21, doi:10.1371/journal.pone.0226989#5
- q14: recall 0.00; gold not in top 5: doi:10.1186/s12970-018-0215-1#3, doi:10.1186/s12970-018-0215-1#18; top 5: doi:10.1186/s12970-017-0177-8#38, doi:10.1186/s12970-017-0177-8#47, doi:10.1186/s12970-018-0215-1#17, doi:10.1186/s12970-017-0177-8#1, doi:10.1186/s12970-017-0177-8#46
- q15: recall 0.60; gold not in top 5: doi:10.3389/fphys.2025.1611468#2, doi:10.3389/fphys.2025.1611468#26; top 5: hevy:79e3ea43-2827-4a27-a491-8d267110390a, doi:10.3389/fphys.2025.1611468#23, doi:10.3389/fphys.2025.1611468#25, doi:10.3389/fphys.2025.1611468#30, doi:10.3389/fphys.2025.1611468#3
- q16: recall 0.80; gold not in top 5: doi:10.3390/ijerph17197339#17; top 5: hevy:febe2d29-60b9-4dc0-8646-66c20bf9dc6e, doi:10.3390/ijerph17197339#1, doi:10.3390/ijerph17197339#24, doi:10.3390/ijerph17197339#25, doi:10.3390/ijerph17197339#19
- q17: recall 0.60; gold not in top 5: doi:10.7717/peerj.14142#3, doi:10.7717/peerj.14142#28; top 5: hevy:7069ebc9-3d1c-481c-a2fc-50ae0ae7906c, doi:10.7717/peerj.14142#39, doi:10.7717/peerj.14142#7, doi:10.7717/peerj.14142#35, doi:10.3390/sports9020032#27
- q18: recall 0.75; gold not in top 5: doi:10.3389/fspor.2024.1429789#36; top 5: hevy:e8163c23-e5c3-4140-8a6a-351a4b4a7550, doi:10.3389/fspor.2024.1429789#40, doi:10.3389/fspor.2024.1429789#3, doi:10.3389/fspor.2024.1429789#35, doi:10.3389/fspor.2024.1429789#33
- q19: recall 0.75; gold not in top 5: doi:10.1186/s40798-023-00633-0#28; top 5: hevy:41807ac5-b4a6-4e96-91f7-f6d7380f044d, doi:10.1186/s40798-023-00633-0#27, doi:10.1186/s40798-023-00633-0#35, doi:10.1186/s40798-023-00633-0#26, doi:10.1186/s40798-023-00633-0#34
