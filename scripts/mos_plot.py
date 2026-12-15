from designs import OPTIONS # Wingbox designs
import geometry as geo # Wingbox geometry
import numpy as np
import matplotlib.pyplot as plt

'''
We want to plot three graphs, one for each design. Each graph will have the distance along the chord on the x-axis, and the stress on the y-axis. 
We want only the most critical (i.e. largest) stress to be displayed. This is done first creating a Margin of Safety (MoS) array, in which all of the applied
stresses for every load case are compared. A new array is created when plotting the graph, where every entry will be the minimal across a row of the MoS array.
This is done using a NumPy function, so it's probably pretty efficient. 
'''

'''
The applied array is a numpy array with shape (3, N, 9). You fill it can fill it using the following example:

--- EXAMPLE ---
    # Initialize applied array (N is the total number of points!)
    applied_arr = np.empty((3,N,9))

    # Look at each design option
    for i in range(3):
        DESIGN = OPTIONS[i]

        # For each design, fill total array w/ each load case
        for case_id in range(1,10): 
            applied_arr[i,:,(case_id - 1)] = applied_stress(case_id, DESIGN)

Here, applied_stress() is a function that outputs a (N,) shaped numpy array for a specific load case and wingbox design. 
'''

def mos_plot(N, applied_arr, failure_stress, file_output_string):

    y_arr = np.linspace(0, geo.b/2, N)

    # Prepare for plotting
    fig, axes = plt.subplots(3, 1, sharex=True)

    for i in range(3): # For all three designs
        DESIGN = OPTIONS[i] # Iterate across designs

        # Initialize total array
        mos_arr = np.empty((N,9))

        # Fill MoS array
        mos_arr = failure_stress / applied_arr[i]

        # Plot the most critical stresses. Last point is ignored because of janky shit
        axes[i].plot(y_arr[:-1], np.min(mos_arr, axis=1)[:-1])
        axes[i].set_title(f"{DESIGN.name}")
        axes[i].set_xlabel("y-coordinate [m]")
        axes[i].set_ylabel("Margin of Safety [-]")
        axes[i].grid(True, linestyle="--", alpha=0.5)
        
        axes[i].set_ylim(0, 4) # Clamps bounds for view window between 0 and 4 so extremities don't determine the scale
        axes[i].axhline(1, color="red")

        # Find the minimal minimal value:
        min_id = np.argmin(np.min(mos_arr, axis=1)[:-1])
        print(f"For {DESIGN.name}, the lowest MoS is {np.min(mos_arr, axis=1)[:-1][min_id]} and is found at y = {y_arr[min_id]}")

    fig.tight_layout()
    fig.savefig(file_output_string, format='eps', dpi=1000)
    plt.show()