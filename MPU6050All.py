import sys
import numpy as np
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import deque

# ----- CONFIG -----
PORT = 'COM3'  # Change to your Arduino port
BAUD = 115200
WINDOW = 200  # Number of samples in time series

# Initialize serial
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
except serial.SerialException:
    print(f"⚠️ Could not open {PORT}. Check the port name and connection.")
    sys.exit(1)

# ----- Buffers -----
pitch_buf = deque(maxlen=WINDOW)
roll_buf = deque(maxlen=WINDOW)
yaw_buf = deque(maxlen=WINDOW)
x_idx = deque(maxlen=WINDOW)

# ----- Figure setup -----
fig = plt.figure(figsize=(14, 8))

# (1) 3D Boat visualization
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
ax1.set_xlim([-2, 2])
ax1.set_ylim([-2, 2])
ax1.set_zlim([-2, 2])
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
ax1.set_title('3D Boat Orientation')

# (2) Time series plot
ax2 = fig.add_subplot(1, 2, 2)
(line_pitch,) = ax2.plot([], [], 'r-', label="Pitch (°)")
(line_roll,) = ax2.plot([], [], 'g-', label="Roll (°)")
(line_yaw,) = ax2.plot([], [], 'b-', label="Yaw (°)")
ax2.set_xlim(0, WINDOW)
ax2.set_ylim(-180, 180)
ax2.set_xlabel("Samples")
ax2.set_ylabel("Angle (°)")
ax2.set_title("Pitch, Roll, Yaw vs Time")
ax2.legend(loc="upper right")
ax2.grid(True)


# ----- Boat geometry -----
def create_boat():
    """Create a simple boat shape (hull + deck)"""
    # Hull (rectangular box)
    hull_vertices = np.array([
        [-1, -0.3, -0.2],  # bottom front left
        [1, -0.3, -0.2],  # bottom front right
        [1, 0.3, -0.2],  # bottom back right
        [-1, 0.3, -0.2],  # bottom back left
        [-0.8, -0.3, 0.2],  # top front left
        [0.8, -0.3, 0.2],  # top front right
        [0.8, 0.3, 0.2],  # top back right
        [-0.8, 0.3, 0.2],  # top back left
    ])

    # Define the 6 faces of the hull
    hull_faces = [
        [hull_vertices[0], hull_vertices[1], hull_vertices[5], hull_vertices[4]],  # front
        [hull_vertices[2], hull_vertices[3], hull_vertices[7], hull_vertices[6]],  # back
        [hull_vertices[0], hull_vertices[3], hull_vertices[7], hull_vertices[4]],  # left
        [hull_vertices[1], hull_vertices[2], hull_vertices[6], hull_vertices[5]],  # right
        [hull_vertices[0], hull_vertices[1], hull_vertices[2], hull_vertices[3]],  # bottom
        [hull_vertices[4], hull_vertices[5], hull_vertices[6], hull_vertices[7]],  # top/deck
    ]

    return hull_faces


def rotation_matrix(roll, pitch, yaw):
    """Create rotation matrix from Euler angles (in degrees)"""
    roll = np.radians(roll)
    pitch = np.radians(pitch)
    yaw = np.radians(yaw)

    # Rotation around X-axis (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])

    # Rotation around Y-axis (pitch)
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])

    # Rotation around Z-axis (yaw)
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])

    # Combined rotation: Rz * Ry * Rx
    return Rz @ Ry @ Rx


boat_faces_data = create_boat()
# Separate faces and colors
boat_faces = [face for face, color in boat_faces_data]
boat_colors = [color for face, color in boat_faces_data]
boat_collection = Poly3DCollection(boat_faces, alpha=1.0, facecolors=boat_colors,
                                   edgecolor='black', linewidths=1.5)
ax1.add_collection3d(boat_collection)

# Reference axes
axis_length = 1.5
axes_lines = [
    ax1.plot([0, axis_length], [0, 0], [0, 0], 'r-', linewidth=2)[0],  # X - red
    ax1.plot([0, 0], [0, axis_length], [0, 0], 'g-', linewidth=2)[0],  # Y - green
    ax1.plot([0, 0], [0, 0], [0, axis_length], 'b-', linewidth=2)[0],  # Z - blue
]

# Text display for angles
angle_text = ax1.text2D(0.05, 0.95, '', transform=ax1.transAxes, fontsize=10,
                        verticalalignment='top', family='monospace')


def update_boat(roll, pitch, yaw):
    """Update boat orientation based on roll, pitch, yaw"""
    R = rotation_matrix(roll, pitch, yaw)

    # Rotate boat faces
    rotated_faces = []
    for face in boat_faces:
        rotated_face = [R @ vertex for vertex in face]
        rotated_faces.append(rotated_face)

    boat_collection.set_verts(rotated_faces)

    # Update reference axes
    x_axis = R @ np.array([axis_length, 0, 0])
    y_axis = R @ np.array([0, axis_length, 0])
    z_axis = R @ np.array([0, 0, axis_length])

    axes_lines[0].set_data([0, x_axis[0]], [0, x_axis[1]])
    axes_lines[0].set_3d_properties([0, x_axis[2]])

    axes_lines[1].set_data([0, y_axis[0]], [0, y_axis[1]])
    axes_lines[1].set_3d_properties([0, y_axis[2]])

    axes_lines[2].set_data([0, z_axis[0]], [0, z_axis[1]])
    axes_lines[2].set_3d_properties([0, z_axis[2]])

    # Update text
    angle_text.set_text(f'Roll:  {roll:7.2f}°\nPitch: {pitch:7.2f}°\nYaw:   {yaw:7.2f}°')


def parse_line(line):
    """Parse serial line: expecting 'pitch,roll,yaw'"""
    try:
        parts = line.strip().split(',')
        if len(parts) != 3:
            return None, None, None
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None, None, None


def init():
    line_pitch.set_data([], [])
    line_roll.set_data([], [])
    line_yaw.set_data([], [])
    update_boat(0, 0, 0)
    return (line_pitch, line_roll, line_yaw, boat_collection, *axes_lines, angle_text)


def update(frame):
    """Animation update function"""
    for _ in range(5):  # Read multiple lines quickly
        raw = ser.readline().decode(errors='ignore').strip()
        if not raw:
            break
        pitch, roll, yaw = parse_line(raw)
        if pitch is None:
            continue

        pitch_buf.append(pitch)
        roll_buf.append(roll)
        yaw_buf.append(yaw)
        x_idx.append(len(x_idx) + 1 if x_idx else 1)

    # Update time series
    xs = list(range(len(x_idx)))
    line_pitch.set_data(xs, list(pitch_buf))
    line_roll.set_data(xs, list(roll_buf))
    line_yaw.set_data(xs, list(yaw_buf))
    ax2.set_xlim(max(0, len(xs) - WINDOW), max(WINDOW, len(xs)))

    # Update 3D boat
    if pitch_buf and roll_buf and yaw_buf:
        update_boat(roll_buf[-1], pitch_buf[-1], yaw_buf[-1])

    return (line_pitch, line_roll, line_yaw, boat_collection, *axes_lines, angle_text)


# ----- Run animation -----
ani = animation.FuncAnimation(fig, update, init_func=init, interval=30, blit=False)
plt.tight_layout()
plt.show()

# Close serial port when done
ser.close()