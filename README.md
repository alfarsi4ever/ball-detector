# Panda Ball Finder

Web app that finds the teal panda ball in the camera view (or in a photo) and tells you where it is.

- `index.html` is the whole app (no install, no server code). Generated from `src/page.html` by `./build.sh`.
- Live camera needs https. Easiest: GitHub Pages (Settings > Pages > Deploy from a branch > pick the branch, folder `/ (root)`), then open the page URL on your phone, tap Start camera, and use "Add to Home Screen" to get an app icon.
- Without https the page still works in photo mode (Take or choose a photo).
- Tap the ball in the picture to teach the app its colour; Reset colour goes back to teal.
- `reference/detector.py` is the same algorithm in Python/numpy.
