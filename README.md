# ImageEpicycles
Generate epicycles that trace out image contours

![til](./assets/demo.gif)

## Processing Pipeline
The pipeline has three parts: image processing to extract the outline, sorting points in the outline to obtain a visually appealing trace, and extracting frequency information in the trace.

![](assets/pipeline.png)

### Contour Extraction (Image Processing)
Contours provide the raw data that traces the image outline. OpenCV provides a straightforward process for obtaining the countours:
1. Convert the image to grayscale
2. Run `canny` and `findCountours` to extract the edges as array(s) of points
3. Concatenate the array(s) into one big array

### Outline Recovery (Sorting)
Unfortunately, the OpenCV output is not guaranteed to produce a visually appealing trace. Imagine many evenly-spaced points arranged in a circle. If you were asked to draw a curve that connects all the dots, you would likely draw the original circle. However, drawing that circle requires semantic context unavailable to OpenCV. The OpenCV output could just as easily be a zig-zag nothing like the circle.

![](assets/circle_zigzag.png)

In practice, OpenCV consistently produced a messy zig-zag that did not resemble the desired outline. This not only prevented the outline from looking like the original image, it also introduced high-frequency content that complicated the fourier decomposition. To recover an outline that resembled the original image, I turned to solutions to the traveling salesman problem (TSP). These algorithms search for the shortest path connecting a set of points. Since multiple zig-zags are longer than one zag between two groups of points, TSP algorithms usually produced an outline more closely resembling the original image. TODO: discuss how this is a kind of sorting

TODO: figure

### Fourier Decomposition (Complex DFT)


## References
* https://www.geeksforgeeks.org/python/how-to-display-an-opencv-image-in-python-with-matplotlib/
* https://docs.opencv.org/3.4.20/d4/d73/tutorial_py_contours_begin.html
* https://en.wikipedia.org/wiki/Travelling_salesman_problem
* https://developers.google.com/optimization/routing/tsp
* https://www.geeksforgeeks.org/dsa/traveling-salesman-problem-using-branch-and-bound-2/
* https://www.dynamicmath.xyz/fourier-epicycles/