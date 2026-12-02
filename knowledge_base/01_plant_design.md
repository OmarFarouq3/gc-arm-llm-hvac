# Plant design and layout

- The plant is a water-cooled chiller plant that serves a 12-floor large office building; each floor has one air-handling unit (AHU) with a chilled-water cooling coil.
- The plant has three identical chillers. Each chiller has its own constant-speed primary chilled-water pump and its own constant-speed condenser water pump.
- Primary/secondary arrangement: the three primary chilled-water loops (CWL_PRI) join and feed a secondary loop (CWL_SEC) with two identical variable-speed pumps. A bypass (decoupler) line between the loops balances primary and secondary flow.
- Condenser side: the three condenser water loops join (CDWL) and feed three identical cooling towers (CT). A three-way mixing valve (TWV_CTRL) lets part of the condenser water bypass the towers.
- Equipment runs in sets: starting one chiller also starts one cooling tower, one condenser water pump and one primary chilled-water pump. Unit numbers _1, _2, _3 in variable names identify the set.
- Plant COP counts chillers, cooling-tower fans and all pumps, so it is always lower than chiller COP.

<!-- Units and definitions of the variables (COP, approach, delta T, ...) are in glossary.md,
     which adds one line per variable of the rule to every prompt; they are not repeated here. -->
