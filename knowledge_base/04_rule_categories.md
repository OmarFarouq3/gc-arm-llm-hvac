# How to judge mined association rules

<!-- The definitions of the four categories (0 normal operation, 1 design anomaly, 2 operational
     anomaly, 3 performance degradation) are given in every prompt (src/llm_diagnose.py,
     CATEGORY_DEFINITIONS), so they are not repeated here. -->

- Support says how often the pattern occurs and confidence how reliable it is; lift above 1 means the items occur together more often than by chance. A rule can have high confidence and still describe normal operation if it only restates the control sequence, the weather or the load.
- When a rule involves outdoor dry-bulb or wet-bulb temperature, first check whether the control sequence alone explains it before calling it an anomaly.
