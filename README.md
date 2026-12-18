# ImageEpicycles
Generate epicycles that trace out images.

Epicycles are one of [the oldest models for celestial motion](https://en.wikipedia.org/wiki/Deferent_and_epicycle), and made routine appearances in my feeds tracing Pokemon silhouettes circa 2026. This repository is my attempt to recreate those animations, in my own style, without the use of AI.

![til](./assets/demo.gif)

## Getting Started
[`ImageEpicycle.py`](./ImageEpicycle.py) is the entrypoint for generating epicycles. It both exports the `ImageEpicycle` class and runs as a tuning GUI program. `pip install -r requirements.txt` will install its dependencies in the usual manner. 

[assets/demo.py](./assets/demo.py) provides the code which generated the opening animation.

### GUI
> [!NOTE]
> Under Construction

 Running `python3 ImageEpicycle.py <path_to_image>` will bring up a GUI for tuning the epicycle generation process. GUI-based epicycle generation features are still under construction, but it helped find the parameters used in the animation at start of this README.

![](assets/gui.png)

### ImageEpicycle Class


```
from ImageEpicycle import ImageEpicycle

ie = ImageEpicycle("./assests/test.png")
# TODO: add parameter setters and demo them here
ie.retrace()  # fast part of the pipeline
ie.epidata()  # slow part of the pipeline
```

## Processing Pipeline

The pipeline has three parts: image processing to extract the outline, sorting points in the outline to obtain a visually appealing trace, and generating the epicycle from the trace.

![](assets/pipeline.png)

### Contour Extraction (Image Processing)
Contours provide the raw data that traces the image outline. OpenCV provides a straightforward process for obtaining the contours:
1. Convert the image to grayscale
2. Use `canny` to extract the edges
3. Run `findCountours` to get pixel coordinates tracing the edges
4. Concatenate the array(s) into one big array

![](assets/contours.png)

### Outline Recovery (Sorting)
Unfortunately, the OpenCV output is not guaranteed to produce a visually appealing trace. Imagine many evenly-spaced points arranged in a circle. If you were asked to draw a curve that connects all the dots, you would likely draw the original circle. However, drawing that circle requires semantic context unavailable to OpenCV. The OpenCV output could just as easily be a zig-zag nothing like the circle.

![](assets/circle_zigzag.png)

In practice, OpenCV consistently produced a messy zig-zag that did not resemble the desired outline. This not only prevented the outline from looking like the original image, it also introduced high-frequency content that complicated the fourier decomposition. To recover an outline that resembled the original image, I turned to solutions to the traveling salesman problem (TSP). These algorithms search for the shortest path connecting a set of points. Since multiple zig-zags are longer than one zag between two groups of points, TSP algorithms usually produced an outline more closely resembling the original image. TODO: discuss how this is a kind of sorting

![](assets/trace_comparison.png)

### Epicycle Generation (Complex DFT)

Epicycles map angular phase (one dimension) to (x, y) coordinates (two dimensions), but the Fourier transform cannot change the dimension of the input data. We get around this by encoding the two-dimensional (x, y) coordinates as a one-dimensional complex signal `x + jy`. The complex DFT then gives the familiar frequency representation of a 1D signal (minus complex symmetry). From there, we can animate the frequency components that trace the outline, apply lossy compression, or both.

## References
* https://docs.opencv.org/3.4.20/d3/d05/tutorial_py_table_of_contents_contours.html
* https://en.wikipedia.org/wiki/Travelling_salesman_problem
* https://developers.google.com/optimization/routing/tsp
* https://www.dynamicmath.xyz/fourier-epicycles/
* https://books.google.com/books/about/Discrete_time_Signal_Processing.html?id=mYsoAQAAMAAJ