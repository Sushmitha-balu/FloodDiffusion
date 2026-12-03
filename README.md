FloodDiffusion-as-a-Service

Text-Guided Human Motion Generation Using FloodDiffusion

1. Project Overview

This project implements a text-guided human motion generation system
using the pretrained FloodDiffusion model.

The application allows users to enter a natural language prompt, such as
“a person walking forward” or “a person jumping,” and generates a
corresponding 3D human motion animation.

The main goal is to make AI-based motion generation accessible through a
simple interface. The system uses a Python backend for motion generation
and a browser-based interface to visualize the generated animation.

2. Project Objectives

-   Study and understand the FloodDiffusion research paper and
    implementation.
-   Run the pretrained model and generate human motion from text
    prompts.
-   Develop a cloud-based motion generation application.
-   Visualize generated human motion using a 3D animated character.
-   Test the model using different action prompts and analyze the
    results.

3. Technologies Used

  Technology                  Purpose
  --------------------------- -------------------------------
  Python                      Main programming language
  Google Colab                Cloud execution environment
  PyTorch                     Deep learning framework
  Hugging Face Transformers   Loading the pretrained model
  FloodDiffusionTiny          Text-guided motion generation
  FastAPI                     Backend API
  HTML, CSS, JavaScript       Frontend interface
  Three.js                    3D motion visualization
  NumPy                       Motion data processing

4. System Architecture

The application follows a client-server architecture.

Frontend: - Provides a text prompt input field. - Allows users to select
the motion generation length. - Sends requests to the backend. -
Displays the generated 3D human animation.

Backend: - Loads the pretrained FloodDiffusionTiny model. - Receives
text prompts from the frontend. - Generates human motion features. -
Converts the generated motion into 3D joint coordinates. - Returns the
motion data for visualization.

Motion Visualization: - Uses Three.js to display the generated
animation. - Represents the human body using a 3D mannequin-style
character. - Includes a floor grid, shadows, and a motion path for
visualization.

5. Repository Structure

FloodDiffusion-as-a-Service/ | |– README.md | |–
FloodDiffusion_Final.ipynb

The notebook contains the project implementation, including model
loading, motion generation, motion processing, backend setup, and
application visualization.

6. Requirements

The project is designed to run in Google Colab.

Recommended environment: - Google Colab - Python - GPU runtime (NVIDIA
T4 recommended) - Internet connection to download the pretrained model
and required dependencies

The notebook installs and configures the required dependencies.

7. How to Run the Project

Follow these steps to run the application and reproduce the demo
results.

Step 1: Open the GitHub Repository Open this repository and locate the
project notebook.

Step 2: Open the Notebook in Google Colab 1. Download the .ipynb
notebook from this repository. 2. Open Google Colab:
https://colab.research.google.com/ 3. Select File > Upload notebook. 4.
Upload the downloaded notebook.

Step 3: Enable GPU Runtime 1. Open Runtime > Change runtime type. 2.
Select T4 GPU under Hardware accelerator, if available. 3. Click Save.

Step 4: Execute the Notebook 1. Run the notebook cells from top to
bottom. 2. Allow the notebook to install the required dependencies. 3.
Load the pretrained FloodDiffusionTiny model. 4. Wait for the model
initialization to complete.

Note: The first execution may take longer because the model and required
packages need to be downloaded.

Step 5: Launch the Application Execute the application setup and launch
cells in the notebook.

The browser-based interface allows users to enter a text prompt and
generate motion.

Step 6: Generate Human Motion Enter a prompt such as: - A person walking
forward. - A person jumping. - A person waving their right hand. - A
person walking and then sitting down.

Submit the prompt and wait for the model to generate the motion.

Step 7: View the Animation The generated motion is displayed in the 3D
viewer.

Users can inspect the animation and interact with the 3D scene using the
available viewing controls.

8. Model Information

Model: FloodDiffusionTiny Source: ShandaAI/FloodDiffusionTiny Platform:
Hugging Face Framework: PyTorch and Transformers

The model generates HumanML3D motion features. These features are
processed and converted into 3D joint coordinates.

The resulting joint representation has the following structure:

(number_of_frames, 22, 3)

This represents the 3D positions of 22 human body joints across the
generated animation frames.

9. Results and Testing

The application was tested using multiple natural language prompts.

  Test Prompt                              Expected Motion
  ---------------------------------------- -----------------------------
  A person walking forward                 Walking animation
  A person jumping                         Jumping animation
  A person waving their right hand         Right-hand waving animation
  A person walking and then sitting down   Walking followed by sitting

The tests demonstrate that the system can generate different human
actions based on text prompts.

10. Challenges and Solutions

During development, we faced several challenges:

-   Memory limitations: The full FloodDiffusion model exceeded the
    available Colab system memory. We switched to FloodDiffusionTiny.
-   Dependency conflicts: Different package versions caused
    compatibility issues. We resolved them by adjusting package versions
    and simplifying the environment.
-   Motion coordinate conversion: The model generated motion features
    rather than directly usable 3D joint positions. We implemented
    motion recovery and coordinate transformations.
-   3D visualization: Initial skeleton visualization did not provide a
    realistic appearance. We improved the visualization using a
    mannequin-style character and Three.js.
-   Cloud deployment: Temporary tunneling and connection issues affected
    access to the application. The final implementation uses the Colab
    environment and its browser-accessible interface.

11. Limitations

-   The application depends on an active Google Colab session.
-   The application does not currently have a permanent public
    deployment URL.
-   The Tiny model is used instead of the full FloodDiffusion model
    because of resource limitations.
-   The 3D character is a mannequin-style representation rather than a
    fully realistic human model.
-   Motion generation depends on the quality and interpretation of the
    input prompt.

12. Conclusion

This project demonstrates the implementation of a text-guided human
motion generation system using FloodDiffusion.

We successfully loaded the pretrained model, generated different human
actions from natural language prompts, processed the generated motion
into 3D joint coordinates, and visualized the results through a
browser-based application.

The project helped us understand diffusion-based motion generation,
model deployment, backend development, and real-time 3D visualization.

13. Demo

The final project presentation and demonstration video show the
application generating and visualizing human motion from different text
prompts.

Team: 8
Course: ITCS 6166-Computer Communications and Networks
Institution: UNCC
