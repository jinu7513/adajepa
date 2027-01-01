# Bright Cyan and Bright Orange · matched deployment RGB
![Task 0](comparison.png)

Original 224 × 224 [Cyan](cyan_00_start.png) and [Orange](orange_00_start.png) inputs. Task 0 was a timeout in Cyan and a success in Orange for S7 training seed 0, eval seed 100. Bottom images show the requested goal observations. The central view magnifies the same pixels without smoothing.

[All 200 PNGs](matched_rgb.zip) include the initial and goal observations for all 50 tasks in both conditions. Run export.py on the research server to extract the stored RGB arrays, verify hashes against the registered four36 images and compare physical states. The renderer lightens the interior by 1.2 with clipping and retains the nominal color on the outline. [Contrast](contrast.csv) reports absolute differences in linearized sRGB relative luminance between flat colors. The rim differs less from white and green in Cyan, more from the blue agent. This does not measure spatial blur, encoder discriminability or the cause of planning failure.
