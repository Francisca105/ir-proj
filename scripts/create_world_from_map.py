import cv2
import yaml
import numpy as np
import argparse
from collections import deque
import xml.etree.ElementTree as ET
from xml.dom import minidom


def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate a Gazebo world with boxes from a PGM map.")
    parser.add_argument("--pgm-file", required=True, help="Path to the .pgm map file.")
    parser.add_argument("--yaml-file", required=True, help="Path to the .yaml map metadata file.")
    parser.add_argument("--rgb-color", required=True, help="Target RGB color of the rectangles, format: 'R,G,B'.")
    parser.add_argument("--num-rects", required=True, type=int, help="The exact number of rectangles to find.")
    parser.add_argument("--output-file", default="lab.world", help="Name of the output Gazebo world file.")
    parser.add_argument("--box-height", type=float, default=1.0, help="Height (z-axis) of the boxes in Gazebo.")
    return parser.parse_args()


def parse_rgb(rgb_string):
    """Converts an 'R,G,B' string to a tuple of integers."""
    try:
        r, g, b = map(int, rgb_string.split(','))
        return (r, g, b)
    except ValueError:
        raise ValueError("Invalid RGB format. Please use 'R,G,B', e.g., '255,0,0'.")


def rgb_to_grayscale(rgb_tuple):
    """Converts an RGB tuple to a single grayscale value using luminosity formula."""
    # Standard formula for converting RGB to grayscale (Luminosity method)
    # Y = 0.299*R + 0.587*G + 0.114*B
    r, g, b = rgb_tuple
    return int(0.299 * r + 0.587 * g + 0.114 * b)


def find_rectangles(image, target_gray_value, num_rects_to_find):
    """Finds non-touching rectangles of a specific color in the image."""
    height, width = image.shape
    visited = np.zeros((height, width), dtype=bool)
    found_rectangles = []

    for rect_num in range(num_rects_to_find):
        print("Rect number:", rect_num)
        # Find the first unvisited pixel with the target color
        start_pos = None
        for r in range(height):
            for c in range(width):
                if not visited[r, c] and image[r, c] == target_gray_value:
                    start_pos = (r, c)
                    break
            if start_pos:
                break

        if not start_pos:
            print(f"Warning: Found only {len(found_rectangles)} rectangles, but expected {num_rects_to_find}.")
            break

        # Breadth-First Search (BFS) to find the bounds of the rectangle
        q = deque([start_pos])
        visited[start_pos] = True
        min_r, max_r = start_pos[0], start_pos[0]
        min_c, max_c = start_pos[1], start_pos[1]

        while q:
            r, c = q.popleft()

            # Update bounding box
            min_r = min(min_r, r)
            max_r = max(max_r, r)
            min_c = min(min_c, c)
            max_c = max(max_c, c)

            # Check 4 direct neighbors
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width and \
                        not visited[nr, nc] and image[nr, nc] == target_gray_value:
                    visited[nr, nc] = True
                    q.append((nr, nc))


        found_rectangles.append((min_c, min_r, max_c, max_r))


    return found_rectangles


def generate_gazebo_world(rectangles_px, map_info, image_shape, box_height, output_path):
    """Generates the Gazebo .world file from rectangle data."""
    # Get map parameters
    resolution = map_info['resolution']
    origin = map_info['origin']
    img_height = image_shape[0]

    # Start building the XML structure
    sdf = ET.Element('sdf', version='1.6')
    world = ET.SubElement(sdf, 'world', name='default')

    # --- FIX START ---
    # Add basic lighting and physics (Corrected Method)
    # We must create the parent element first, then create the child and set its text.
    include_sun = ET.SubElement(world, 'include')
    uri_sun = ET.SubElement(include_sun, 'uri')
    uri_sun.text = 'model://sun'

    include_ground = ET.SubElement(world, 'include')
    uri_ground = ET.SubElement(include_ground, 'uri')
    uri_ground.text = 'model://ground_plane'
    # --- FIX END ---

    # Process each rectangle
    for i, (min_c, min_r, max_c, max_r) in enumerate(rectangles_px):
        # 1. Calculate size in meters
        width_m = (max_c - min_c + 1) * resolution
        depth_m = (max_r - min_r + 1) * resolution  # Corresponds to y-axis in Gazebo
        height_m = box_height

        # 2. Calculate center in pixel coordinates
        center_c_px = (min_c + max_c) / 2.0
        center_r_px = (min_r + max_r) / 2.0

        # 3. Convert pixel center to world coordinates
        center_x_world = origin[0] + center_c_px * resolution
        center_y_world = origin[1] + (img_height - center_r_px) * resolution
        center_z_world = height_m / 2.0

        # Create the model XML
        model = ET.SubElement(world, 'model', name=f'box_{i}')
        pose = ET.SubElement(model, 'pose')
        pose.text = f'{center_x_world} {center_y_world} {center_z_world} 0 0 0'

        link = ET.SubElement(model, 'link', name='link')

        # Collision
        collision = ET.SubElement(link, 'collision', name='collision')
        geometry_coll = ET.SubElement(collision, 'geometry')
        box_coll = ET.SubElement(geometry_coll, 'box')
        size_coll = ET.SubElement(box_coll, 'size')
        size_coll.text = f'{width_m} {depth_m} {height_m}'

        # Visual
        visual = ET.SubElement(link, 'visual', name='visual')
        geometry_vis = ET.SubElement(visual, 'geometry')
        box_vis = ET.SubElement(geometry_vis, 'box')
        size_vis = ET.SubElement(box_vis, 'size')
        size_vis.text = f'{width_m} {depth_m} {height_m}'

        material = ET.SubElement(visual, 'material')
        script = ET.SubElement(material, 'script')
        uri_material = ET.SubElement(script, 'uri')
        uri_material.text = 'file://media/materials/scripts/gazebo.material'
        name_material = ET.SubElement(script, 'name')
        name_material.text = 'Gazebo/Grey'

        ET.SubElement(model, 'static').text = 'true'

    # Write to file with pretty printing
    xml_string = ET.tostring(sdf, 'utf-8')
    pretty_xml = minidom.parseString(xml_string).toprettyxml(indent="  ")

    with open(output_path, "w") as f:
        f.write(pretty_xml)


def main():
    """Main execution function."""
    args = parse_arguments()

    # 1. Load map metadata
    print(f"Loading YAML file: {args.yaml_file}")
    with open(args.yaml_file, 'r') as f:
        map_info = yaml.safe_load(f)

    # 2. Load PGM image as grayscale
    print(f"Loading PGM file: {args.pgm_file}")
    image = cv2.imread(args.pgm_file, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Could not read image file {args.pgm_file}")
        return

    # 3. Convert target RGB to grayscale
    target_rgb = parse_rgb(args.rgb_color)
    target_gray = rgb_to_grayscale(target_rgb)
    print(f"Target RGB {target_rgb} corresponds to grayscale value {target_gray}.")

    # 4. Find rectangles in the image
    print(f"Searching for {args.num_rects} rectangles with grayscale value {target_gray}...")
    rectangles_px = find_rectangles(image, target_gray, args.num_rects)

    if not rectangles_px:
        print("No rectangles found. Exiting.")
        return
    print(f"Found {len(rectangles_px)} rectangles.")

    # 5. Generate the Gazebo world file
    print(f"Generating Gazebo world file at: {args.output_file}")
    generate_gazebo_world(rectangles_px, map_info, image.shape, args.box_height, args.output_file)
    print("Done!")


if __name__ == "__main__":
    main()