# Missing glosses

25 target glosses have no ASL Citizen data (after
variant folding and aliases). They must be SELF-RECORDED with
`python tools\record_sign.py --gloss <NAME>` before they can be
recognized; until then the model simply does not know them (its output
layer contains only the training vocabulary).

- HI (greetings_social)
- GOOD-MORNING (greetings_social)
- GOOD-AFTERNOON (greetings_social)
- GOOD-NIGHT (greetings_social)
- SEE-YOU-LATER (greetings_social)
- EXCUSE-ME (greetings_social)
- SHE (pronouns_people)
- DON'T-UNDERSTAND (basic_conversation)
- EXPLAIN (basic_conversation)
- QUESTION (basic_conversation)
- REPEAT (basic_conversation)
- JOB (workplace_meetings)
- COMPANY (workplace_meetings)
- CUSTOMER (workplace_meetings)
- SOLUTION (workplace_meetings)
- DEADLINE (workplace_meetings)
- BUILD (common_actions)
- SEARCH (common_actions)
- HOW-MANY (questions_modality)
- HOW-MUCH (questions_modality)
- MAY (questions_modality)
- CORRECT (questions_modality)
- FIVE (numbers_time)
- TEN (numbers_time)
- EMERGENCY (daily_needs)