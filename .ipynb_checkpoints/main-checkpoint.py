import cv2
import numpy as np
import math
from utils import ExpMovingAverage, dist2line

USE_VIDEO = True
SKIP_FRAMES = 2  # Process every 2nd frame for speed

# Constants
SCAN_STEP = 5
LINE_REJECT_DEGREES = 10
BW_THRESHOLD = 250
BORDERX = 10
MAX_RESPONSE_DIST = 5
CANNY_MIN_THRESHOLD = 1
CANNY_MAX_THRESHOLD = 50
HOUGH_THRESHOLD = 100
HOUGH_MIN_LINE_LENGTH = 100
HOUGH_MAX_LINE_GAP = 200
CAR_DETECT_LINES = 4
CAR_H_LINE_LENGTH = 10
MAX_VEHICLE_SAMPLES = 30
CAR_DETECT_POSITIVE_SAMPLES = MAX_VEHICLE_SAMPLES - 2
MAX_VEHICLE_NO_UPDATE_FREQ = 15

K_VARY_FACTOR = 0.2
B_VARY_FACTOR = 20
MAX_LOST_FRAMES = 30

# Colors
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (255, 0, 255)
PURPLE = (255, 0, 255)


class Lane:
    def __init__(self, p0, p1, angle, kl, bl):
        self.p0 = p0
        self.p1 = p1
        self.angle = angle
        self.k = kl
        self.b = bl
        self.votes = 0
        self.visited = False
        self.found = False


class Status:
    def __init__(self):
        self.k = ExpMovingAverage()
        self.b = ExpMovingAverage()
        self.reset = True
        self.lost = 0


class Vehicle:
    def __init__(self):
        self.bmin = None
        self.bmax = None
        self.symmetryX = 0
        self.valid = False
        self.lastUpdate = 0


class VehicleSample:
    def __init__(self):
        self.center = None
        self.radi = 0
        self.frameDetected = 0
        self.vehicleIndex = -1


lane_R = Status()
lane_L = Status()
vehicles = []
samples = []


def find_responses(img, startX, endX, y):
    """Find white/black transitions in image at row y"""
    responses = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    row = gray[y]
    
    step = -1 if endX < startX else 1
    x = startX
    
    while (step == 1 and x <= endX) or (step == -1 and x >= endX):
        if row[x] > BW_THRESHOLD:
            idx = x + step
            while (step == 1 and idx <= endX or step == -1 and idx >= endX) and row[idx] > BW_THRESHOLD:
                idx += step
            responses.append(x)
            x = idx
        x += step
    
    return responses


def find_symmetry_axis_x(half_frame, bmin, bmax):
    """Find vertical symmetry axis in region"""
    gray = cv2.cvtColor(half_frame, cv2.COLOR_BGR2GRAY)
    value = float('inf')
    axisX = -1
    
    xmin, ymin = bmin
    xmax, ymax = bmax
    half_width = half_frame.shape[1] // 2
    
    # Optimize: sample every other pixel
    for x in range(xmin, xmax, 2):
        HS = 0
        for y in range(ymin, ymax):
            for step in range(1, min(half_width, 30)):  # Cap at 30 for speed
                neg = x - step
                pos = x + step
                Gneg = gray[y, neg] if neg >= xmin else 0
                Gpos = gray[y, pos] if pos < xmax else 0
                HS += abs(int(Gneg) - int(Gpos))
        
        if axisX == -1 or value > HS:
            axisX = x
            value = HS
    
    return axisX


def has_vert_response(edges, x, y, ymin, ymax):
    """Check for vertical edge response"""
    if x < 0 or x >= edges.shape[1]:
        return False
    
    has = edges[y, x] > BW_THRESHOLD
    if y - 1 >= ymin:
        has = has and (edges[y-1, x] < BW_THRESHOLD)
    if y + 1 < ymax:
        has = has and (edges[y+1, x] < BW_THRESHOLD)
    return has


def horiz_line(edges, x, y, bmin, bmax, maxHorzGap):
    """Measure horizontal line length"""
    xmin, ymin = bmin
    xmax, ymax = bmax
    
    right = 0
    gap = maxHorzGap
    for xx in range(x, min(x + 100, xmax)):  # Cap at 100 pixels for speed
        if has_vert_response(edges, xx, y, ymin, ymax):
            right += 1
            gap = maxHorzGap
        else:
            gap -= 1
            if gap <= 0:
                break
    
    left = 0
    gap = maxHorzGap
    for xx in range(x - 1, max(x - 100, xmin - 1), -1):  # Cap at 100 pixels
        if has_vert_response(edges, xx, y, ymin, ymax):
            left += 1
            gap = maxHorzGap
        else:
            gap -= 1
            if gap <= 0:
                break
    
    return left + right


def vehicle_valid(half_frame, edges, v):
    """Validate detected vehicle"""
    index = -1
    
    v.symmetryX = find_symmetry_axis_x(half_frame, v.bmin, v.bmax)
    if v.symmetryX == -1:
        return False, index
    
    hlines = 0
    for y in range(v.bmin[1], v.bmax[1], 2):  # Sample every other row
        if horiz_line(edges, v.symmetryX, y, v.bmin, v.bmax, 2) > CAR_H_LINE_LENGTH:
            hlines += 1
    
    midy = (v.bmax[1] + v.bmin[1]) // 2
    
    numClose = 0
    closestDist = float('inf')
    for sample in samples:
        dx = sample.center[0] - v.symmetryX
        dy = sample.center[1] - midy
        Rsqr = dx*dx + dy*dy
        
        if Rsqr <= sample.radi * sample.radi:
            numClose += 1
            if index == -1 or Rsqr < closestDist:
                index = sample.vehicleIndex
                closestDist = Rsqr
    
    return (hlines >= CAR_DETECT_LINES or numClose >= CAR_DETECT_POSITIVE_SAMPLES), index


def remove_old_vehicle_samples(currentFrame):
    """Remove old vehicle samples"""
    global samples
    samples = [s for s in samples if currentFrame - s.frameDetected < MAX_VEHICLE_SAMPLES]


def remove_samples_by_index(index):
    """Remove samples for specific vehicle"""
    global samples
    samples = [s for s in samples if s.vehicleIndex != index]


def remove_lost_vehicles(currentFrame):
    """Remove vehicles not updated recently"""
    for i in range(len(vehicles)):
        if vehicles[i].valid and currentFrame - vehicles[i].lastUpdate >= MAX_VEHICLE_NO_UPDATE_FREQ:
            print(f"\tremoving inactive car, index = {i}")
            remove_samples_by_index(i)
            vehicles[i].valid = False


def vehicle_detection(half_frame, cascade, frame):
    """Detect vehicles using Haar cascade"""
    global samples, vehicles
    
    static_frame = getattr(vehicle_detection, 'frame', 0) + 1
    vehicle_detection.frame = static_frame
    
    remove_old_vehicle_samples(static_frame)
    
    gray = cv2.cvtColor(half_frame, cv2.COLOR_BGR2GRAY)
    rects = cascade.detectMultiScale(gray, 1.05, 2, cv2.CASCADE_SCALE_IMAGE)
    
    if len(rects) > 0:
        print(f"frame {static_frame}: {len(rects)} cars detected")
        edges = cv2.Canny(gray, CANNY_MIN_THRESHOLD, CANNY_MAX_THRESHOLD)
        
        for (x, y, w, h) in rects:
            v = Vehicle()
            v.bmin = (x, y)
            v.bmax = (x + w, y + h)
            v.valid = True
            
            valid, index = vehicle_valid(half_frame, edges, v)
            
            if valid:
                if index == -1:
                    v.lastUpdate = static_frame
                    
                    for j in range(len(vehicles)):
                        if not vehicles[j].valid:
                            index = j
                            break
                    
                    if index == -1:
                        index = len(vehicles)
                        vehicles.append(v)
                else:
                    vehicles[index] = v
                    vehicles[index].lastUpdate = static_frame
                
                vs = VehicleSample()
                vs.frameDetected = static_frame
                vs.vehicleIndex = index
                vs.radi = max(w, h) // 4
                vs.center = ((v.bmin[0] + v.bmax[0]) // 2, (v.bmin[1] + v.bmax[1]) // 2)
                samples.append(vs)
    
    remove_lost_vehicles(static_frame)


def draw_vehicles(half_frame):
    """Draw detected vehicles on frame"""
    for v in vehicles:
        if v.valid:
            cv2.rectangle(half_frame, v.bmin, v.bmax, GREEN, 1)
            midY = (v.bmin[1] + v.bmax[1]) // 2
            cv2.line(half_frame, (v.symmetryX, midY - 10), (v.symmetryX, midY + 10), PURPLE, 1)


def process_side(lanes, edges, right):
    """Process lane detection for one side"""
    side = lane_R if right else lane_L
    
    h, w = edges.shape
    BEGINY = 0
    ENDY = h - 1
    ENDX = w - BORDERX if right else BORDERX
    midx = w // 2
    midy = h // 2
    
    votes = [0] * len(lanes)
    
    for y in range(ENDY, BEGINY - 1, -SCAN_STEP):
        rsp = find_responses(edges, midx, ENDX, y)
        
        if rsp:
            response_x = rsp[0]
            
            dmin = float('inf')
            xmin = float('inf')
            match = -1
            
            for j in range(len(lanes)):
                d = dist2line((lanes[j].p0[0], lanes[j].p0[1]),
                            (lanes[j].p1[0], lanes[j].p1[1]),
                            (response_x, y))
                
                xline = int((y - lanes[j].b) / lanes[j].k) if lanes[j].k != 0 else midx
                dist_mid = abs(midx - xline)
                
                if match == -1 or (d <= dmin and dist_mid < xmin):
                    dmin = d
                    match = j
                    xmin = dist_mid
                    break
            
            if match != -1:
                votes[match] += 1
    
    bestMatch = -1
    mini = float('inf')
    
    for i in range(len(lanes)):
        xline = int((midy - lanes[i].b) / lanes[i].k) if lanes[i].k != 0 else midx
        dist = abs(midx - xline)
        
        if bestMatch == -1 or (votes[i] > votes[bestMatch] and dist < mini):
            bestMatch = i
            mini = dist
    
    if bestMatch != -1:
        best = lanes[bestMatch]
        k_diff = abs(best.k - side.k.get())
        b_diff = abs(best.b - side.b.get())
        
        update_ok = (k_diff <= K_VARY_FACTOR and b_diff <= B_VARY_FACTOR) or side.reset
        
        if update_ok:
            side.k.add(best.k)
            side.b.add(best.b)
            side.reset = False
            side.lost = 0
        else:
            side.lost += 1
            if side.lost >= MAX_LOST_FRAMES and not side.reset:
                side.reset = True
    else:
        side.lost += 1
        if side.lost >= MAX_LOST_FRAMES and not side.reset:
            side.reset = True
            side.k.clear()
            side.b.clear()


def process_lanes(lines, edges, temp_frame):
    """Process detected lanes"""
    left = []
    right = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        angle = math.atan2(dy, dx) * 180 / math.pi
        
        if abs(angle) <= LINE_REJECT_DEGREES:
            continue
        
        dx = 1 if dx == 0 else dx
        k = dy / float(dx)
        b = y1 - k * x1
        
        midx = (x1 + x2) // 2
        if midx < temp_frame.shape[1] // 2:
            left.append(Lane((x1, y1), (x2, y2), angle, k, b))
        elif midx > temp_frame.shape[1] // 2:
            right.append(Lane((x1, y1), (x2, y2), angle, k, b))
    
    for lane in right:
        cv2.line(temp_frame, lane.p0, lane.p1, (0, 0, 255), 2)
    
    for lane in left:
        cv2.line(temp_frame, lane.p0, lane.p1, (255, 0, 0), 2)
    
    if left:
        process_side(left, edges, False)
    if right:
        process_side(right, edges, True)
    
    x = int(temp_frame.shape[1] * 0.55)
    x2 = temp_frame.shape[1]
    y1 = int(lane_R.k.get() * x + lane_R.b.get())
    y2 = int(lane_R.k.get() * x2 + lane_R.b.get())
    cv2.line(temp_frame, (x, y1), (x2, y2), (255, 0, 255), 2)
    
    x = 0
    x2 = int(temp_frame.shape[1] * 0.45)
    y1 = int(lane_L.k.get() * x + lane_L.b.get())
    y2 = int(lane_L.k.get() * x2 + lane_L.b.get())
    cv2.line(temp_frame, (x, y1), (x2, y2), (255, 0, 255), 2)


def main():
    input_path = r"C:\Users\Shweta Ganesh\Downloads\00ed2e85-82bdd22b.mov"
    if input_path:
        input_video = cv2.VideoCapture(input_path)
    else:
        input_video = cv2.VideoCapture(0)
    
    if not input_video.isOpened():
        print("Error: Can't open video")
        return -1
    
    frame_height = int(input_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width = int(input_video.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    cascade = cv2.CascadeClassifier("cars3.xml")
    
    frame_count = 0
    key_pressed = 0
    
    while key_pressed != 27:
        ret, frame = input_video.read()
        if not ret:
            print("Video finished")
            break
        
        frame_count += 1
        
        # Skip frames for speed
        if frame_count % SKIP_FRAMES != 0:
            key_pressed = cv2.waitKey(1)
            continue
        
        # Resize for faster processing
        frame_small = cv2.resize(frame, (frame_width // 2, frame_height // 2))
        half_frame = cv2.pyrDown(frame_small)
        
        # Crop to road area
        h, w = frame_small.shape[:2]
        temp_frame = frame_small[h//2:, :]
        
        # Fast preprocessing
        grey = cv2.cvtColor(temp_frame, cv2.COLOR_BGR2GRAY)
        grey = cv2.GaussianBlur(grey, (5, 5), 0)
        edges = cv2.Canny(grey, CANNY_MIN_THRESHOLD, CANNY_MAX_THRESHOLD)
        
        # Hough line detection
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, HOUGH_THRESHOLD,
                               minLineLength=HOUGH_MIN_LINE_LENGTH,
                               maxLineGap=HOUGH_MAX_LINE_GAP)
        
        if lines is not None:
            process_lanes(lines, edges, temp_frame)
        
        vehicle_detection(half_frame, cascade, frame_small)
        draw_vehicles(half_frame)
        
        cv2.line(temp_frame, (w//2, 0), (w//2, temp_frame.shape[0]), (0, 255, 255), 1)
        
        cv2.imshow("Grey", grey)
        cv2.imshow("Edges", edges)
        cv2.imshow("Color", temp_frame)
        cv2.imshow("Half-frame", half_frame)
        
        key_pressed = cv2.waitKey(1)
    
    input_video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()