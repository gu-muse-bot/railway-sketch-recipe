# Railway sketch recipe

`entry.py` reads population cells and population peaks for one city and writes a railway network.

Method: a bridgeless core joining all peaks (minimum spanning tree, cheapest bridge-covering chords, then detour chords), greedy coverage branches added by newly covered people per kilometre over a grid/terminal candidate graph, then repeated prune and node-relocation cycles that trade track length against coverage, detour and bridge length. Several grid rotations are tried and the shortest feasible network is kept. Fixed seeds; the same city gives the same answer.

Run: `python entry.py city.json network.json`
