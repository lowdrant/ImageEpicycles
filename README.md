# ImageEpicycles
Generate epicycles (think [Spirographs](https://en.wikipedia.org/wiki/Spirograph)!) that trace out images.

Epicycles are one of [the oldest models for celestial motion](https://en.wikipedia.org/wiki/Deferent_and_epicycle), and made routine appearances in my feed tracing Pokemon silhouettes circa 2026. This project is my attempt to create tooling to reproduce those animations and more, in my own style, without the use of AI.

![til](./assets/demo.gif)

## Getting Started
This codebase is written entirely in the [Python programming language](python.org). Running `pip install -r requirements.txt` in the terminal will install its dependencies (see [Pip](https://pip.pypa.io/en/stable/getting-started/) for details). 

[ImageEpicycle.py](./ImageEpicycle.py) is the entrypoint for generating epicycles. Running it as a program will open a GUI. Otherwise, it exports the `ImageEpicycle` class for use in custom programs. [assets/demo.py](./assets/demo.py) contains the code that generated the opening animation.

> [!WARNING]
> Attempting to process image traces with more than 10,000 points may cause Python to crash. `ImageEpicycle` provides a decimation and contour tuning interface to adjust the number of points in the initial image trace.

### GUI
> [!NOTE]
> The "Save" button currently saves the entire GUI window, not just the animation. Until a fix is found, GIF cropping tools like [FFmpeg](https://en.wikipedia.org/wiki/FFmpeg) should suffice.

![til](./assets/guidemo.gif)

#### GUI Element Explanation, Left-to-Right, Top-to-Bottom
###### Load Image
Opens a dialog box to select the file to generate epicycles of. Loading new images will disable the animation until a new one is rendered.
###### Render
Render the animation. This takes a substantial amount of time (by default, one minute), during which the GUI will not respond. Rendering is limited to under 10000 points in the image trace (center plot) for processing power limitations.
###### Save
Save the animation. Currently saves an animation containing the entire GUI. 
###### Leftmost Plot
Displays the image currently loaded into the GUI. Use the "Load Image" button to load a different image.
###### Center Plot
Displays points in the image trace as understood by the processing pipeline. "N=XXX" displays the total number (XXX) points in the trace. The image trace can be changed using the left radio buttons (CHAIN_APPROX_YYY) or the "canny low" and "canny high" sliders.
##### Rightmost Plot
Displays the epicycle animation. The number of terms in the epicycle being animated can be changed using the terms slider.
###### Terms Slider
Sets the number of terms in the epicycle being animated. Changing the number of terms **does not** require re-rendering. Terms are limited to a maximum of 500 for processing reasons. 500 terms usually redraws the image near-perfectly to the human eye. 
###### Left Radio Buttons (CHAIN_APPROX_YYY)
Selects the algorithm used to compress points in the image trace (Center Plot). Lower selections usually result in fewer points. See [cv::ContourApproximationModes](https://docs.opencv.org/3.4.20/d3/dc0/group__imgproc__shape.html#ga4303f45752694956374734a03c54d5ff) for  technical details.
###### Right Radio Buttons
Select the sorting algorithm used to sort the points in the image trace prior to epicycle calculations. "SIMULATED_ANNEALING" is an effective default. See [ORTools TSP local search options](https://developers.google.com/optimization/routing/routing_options#local_search_options) for technical details.
###### Render Time Slider
Sets the maximum render time in seconds. If too low, rendering will fail and the GUI will display a warning. 60 seconds is a safe default for any sorting algorithm (right radio buttons).
###### Canny Low Slider
Set the lower bound [0, 255] for accepting points into the image trace processing. Raising this usually decreases the number of points in the image trace. See [cv.Canny](https://docs.opencv.org/3.4.20/dd/d1a/group__imgproc__feature.html#ga04723e007ed888ddf11d9ba04e2232de) for technical details.
###### Canny High Slider
Set the higher bound [0, 255] for accepting points into the image trace processing. Raising this usually decreases the number of points in the image trace. See [cv.Canny](https://docs.opencv.org/3.4.20/dd/d1a/group__imgproc__feature.html#ga04723e007ed888ddf11d9ba04e2232de) for technical details.

### ImageEpicycle Class

The `ImageEpicycle` class stores epicycle data and provides a convenience API for setting up animations. The processing pipeline takes ~one minute to complete successfully.

```
import matplotlib.pyplot as plt
from ortools.constraint_solver import routing_enums_pb2

from ImageEpicycle import ImageEpicycle

## Configuration (Optional)
ie = ImageEpicycle()  # ImageEpicycle("<filename">) also works
ie.canny_args = (230, 250)  # set canny args: https://docs.opencv.org/3.4.20/dd/d1a/group__imgproc__feature.html#ga04723e007ed888ddf11d9ba04e2232de
ie.time_limit_seconds = 60  # set pipeline time limit: https://developers.google.com/optimization/routing/routing_options#search_limits
ie.first_solution_strategy = (
    routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES
) # https://developers.google.com/optimization/routing/routing_options#first_solution_strategy
ie.local_search_metaheuristic = (
    routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING
) # https://developers.google.com/optimization/routing/routing_options#first_solution_strategy

## Processing Pipeline
ie.load("./assests/test.png")  # if not initialized with file
ie.retrace()  # fast part
ie.epidata()  # slow part

## Data Extraction
N = 10  # number of terms for the epicycle
frames = 100
fig, ax = 
epitrace, coeffs, coeff_idxs = ie.epicycle(N=N)  # raw data for N-term epicycle
line_pts, circ_pts, trace = ie.animdata(N, frames)  # matplotlib FuncAnimation data

## Animation
fig, ax = plt.subplots()
func = ie.animfun(ax, N, frames)  # `func` for `FuncAnimation`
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