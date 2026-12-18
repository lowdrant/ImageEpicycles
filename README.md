# ImageEpicycles
Generate epicycles that trace out images.

Epicycles are one of [the oldest models for celestial motion](https://en.wikipedia.org/wiki/Deferent_and_epicycle), and made routine appearances in my feed tracing Pokemon silhouettes circa 2026. This repository is my attempt to create tooling to reproduce those animations and more, in my own style, without the use of AI.

![til](./assets/demo.gif)

## Getting Started
[`ImageEpicycle.py`](./ImageEpicycle.py) is the entrypoint for generating epicycles. It both exports the `ImageEpicycle` class and runs as a tuning GUI program. `pip install -r requirements.txt` will install its dependencies in the usual manner. 

[assets/demo.py](./assets/demo.py) provides code for generating the opening animation.

> [!WARNING]
> Attempting to process image traces with more than 10,000 points may cause Python to crash. `ImageEpicycle` provides a decimation and contour tuning interface to adjust the number of points in the initial image trace.

### GUI
> [!NOTE]
> Under Construction

Running `python3 ImageEpicycle.py <path_to_image>` will bring up a GUI for tuning the epicycle generation process.GUI-based epicycle generation features are still under construction, but it helped find the parameters used in the animation at start of this README.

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

We want to generate an epicycle that recognizably traces an image. The pipeline here proceeds in three parts: (1) extracing image contours, (2) sorting the points in the contours into a visually appealing order, and (3) generating the epicycle data using the complex Discrete Fourier Transform (DFT).

![](assets/pipeline.png)

### (1) Contour Extraction

Epicycles are computed from paths provided in some flavor of `(x, y)` coordinates. The path which traces a picture, as on stencil paper, closely relates to contours in image processing. The boundaries between different parts of an image, such as text or spots on a leopard, usually have some sudden change in coloration or brightness. These boundaries are called edges, and organizing edges into groups of points is termed contour extraction. The points returned by contour extraction algorithms are exactly the points which will trace out an image.

[OpenCV](https://docs.opencv.org) provides a straightforward means to extract image contours, leveraged here:
1. Convert the image to grayscale
2. Use `canny` to extract the edges
3. Run `findCountours` to get the pixel coordinates of the edges
4. Concatenate the contour array(s) into single array tracing the image 

![](assets/contours.png)

### (2) Point Sorting
Unfortunately, OpenCV generally produces a trace with many large jumps, as in the example above. Given points arranged in a circle, the human brain tends to trace the original circle. Contouring algorithms have no such compunction, and could easily produce a trace resembling a haystack.

![](assets/circle_zigzag.png)

These large jumps introduce two problems for epicycle generation. First, the initial trace may be completely unrecognizable.  Secondly, the volume of large jumps introduces high-frequency information into the epicycle, requiring more high-frequency terms to reproduce the (poorly constructed) trace at the same level of fidelity. Both of these issues are directly related to the distance between consecutive points, and somewhat less directly to the overall distance traveled by the trace (the overall path distance). It stands to reason that minizing the overall path distance will ameliorate both problems. Fortunately, this minimization is well-studied in logistics.

Finding the path (formally, Hamiltonian Cycle) that minimizes the overall path distance for a fixed set of points is known as the [Traveling Salesman (or Salesperson) Problem](https://en.wikipedia.org/wiki/Travelling_salesman_problem). Even approximately solving TSP is famously computationaly expensive, and so this step makes up >90\% of the time spent in the pipeline. This codebase uses [ORTools](https://developers.google.com/optimization) TSP solvers to sort the trace.

### (3) Epicycle Generation
Epicycles effectively trace out a sequence of points by following the end-point of a stack of circles of different sizes rotating at different speeds. This immediately suggests a kind of [Fourier analysis](https://en.wikipedia.org/wiki/Fourier_analysis). Every one-dimensional data sequence decomposes into a sum of cosines and sines under the DFT, implied periodicity aside. However, image traces contain two-dimensional data: `(x, y)` coordinate pairs where the DFT expects one-dimensional data. Image outlines are not sampled uniformly in space, so the 2D DFT does not apply in the usual way. Instead, representing a trace as sequence of complex numbers `x + jy`, where the real and imaginary components represent the horizontal and vertical positions respectively, turns the trace into a one-dimensional signal. The DFT of this complex signal then produces the Fourier series used to produce animations like the opening animation.

### Epilogue (Animation)
The opening animation demonstrates a kind of lossy compression. The 500 most significant terms clearly contribute far more detail than the remaining ~5,500 terms (not shown). Not every term in the Fourier series provides the same amount of information. 

To animate an N-term epicycle
- Sort the full-length Fourier series terms by descending amplitude
- Select the first N (sorted) terms, these will be used to make the epicycle
- Each amplitude is the radius of its corresponding circle in the animation
- The cumsum of the inverse DFT formula determines the center of each circle + the angle of radius of the last circle
- The line connects each point in the cumsum
- When plotting, x is the real component and y is the imaginary component

## References
* https://docs.opencv.org/3.4.20/d3/d05/tutorial_py_table_of_contents_contours.html
* https://en.wikipedia.org/wiki/Travelling_salesman_problem
* https://developers.google.com/optimization/routing/tsp
* https://www.dynamicmath.xyz/fourier-epicycles/
* https://books.google.com/books/about/Discrete_time_Signal_Processing.html?id=mYsoAQAAMAAJ