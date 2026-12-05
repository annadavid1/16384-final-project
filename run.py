# robot gui: http://<ROBOT_IP>:18333
from xarm7_lib import Robot, RealXArm7
from libcapstone import LightsaberDetector
from robot import Kinematics, XARM7_JOINTS, rot_x, rot_y, rot_z, translation
import time
import numpy as np

kinematics = Kinematics(XARM7_JOINTS)
robot = None
detector = None

MAX_V = 15 # mm/s
MAX_W = np.pi/8 # rad/s


def matrix_to_axis_angle(rot):
    theta = np.acos(min(max((rot[0,0]+rot[1,1]+rot[2,2]-1)/2, -1), 1))
    if theta == 0 or theta == np.pi:
        return np.array([0, 0, 0])
    v = 1/(2*np.sin(theta))*np.array([rot[2,1]-rot[1,2], rot[0,2]-rot[2,0], rot[1,0]-rot[0,1]])
    return theta * v

def matrix_to_quat(rot):
    w = 1/2 * np.sqrt(1+rot[0,0]+rot[1,1]+rot[2,2])
    x = (rot[2,1]-rot[1,2])/(4*w)
    y = (rot[0,2]-rot[2,0])/(4*w)
    z = (rot[1,0]-rot[0,1])/(4*w)
    return np.array([w, x, y, z])

def quat_to_matrix(quat):
    w = quat[0]
    x = quat[1]
    y = quat[2]
    z = quat[3]

    R =  np.array([[1 - 2*(y**2 + z**2), 2*(x*y-w*z), 2*(x*z+w*y)],
                    [2*(x*y+w*z), 1 - 2*(x**2+z**2), 2*(y*z - w*z)],
                    [2*(x*z-w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]])
    return R

def quat_to_axis_angle(quat):
    w = quat[0]
    x = quat[1]
    y = quat[2]
    z = quat[3]

    theta = 2 * np.arccos(w)
    t = np.array([ x, y, z]).T
    r = (1 / np.sqrt(1 - w**2)) * t
    return r, theta

def axis_angle_to_quat(axis, angle):
    w = np.cos(angle/2)
    x = axis[0] * np.sin(angle/2)
    y = axis[1] * np.sin(angle/2)
    z = axis[2] * np.sin(angle/2)
    return np.array([w, x, y, z])

def axis_angle_to_matrix(axis, angle):
    K = np.array([[0, -axis[2], axis[1]],[axis[2],0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle)*K +((1-np.cos(angle))*(K@K))
    return R

def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def axis_to_matrix(axis):
    ez = np.array([0,0,1])
    k = np.cross(ez, axis)/np.linalg.norm(np.cross(ez, axis))
    skew = np.array([[0, -k[2], k[1]],[k[2], 0, -k[0]],[-k[1], k[0], 0]])
    R = np.eye(3) + np.linalg.norm(np.cross(ez, axis)) * skew + (1-np.dot(ez, axis)) * (skew @ skew)
    R = R @ np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
    return R

def fk(joints, kinematics):
    last_frame = kinematics.forward_kinematics(joints)[:,:,-1]
    return last_frame[:-1,-1], last_frame[:3,:3]

def jacobian(joints, kinematics):
    frames = kinematics.forward_kinematics(joints)
    J = np.zeros([6,7])
    pe = frames[:3,3, -1]
    z = frames[:3,2,1:]
    o = frames[:3,3,1:]
    dist = pe[:, np.newaxis] - o
    jv = np.cross(z, dist, axis=0)
    jw = z
    J = np.vstack((jv, jw))
    return J

def ikDiff(robot, kinematics, d):
    maxlinear = np.max(np.abs(d[:3]))
    if not maxlinear: maxlinear = 0.0001
    maxangular = np.max(np.abs(d[3:]))
    if not maxangular: maxangular = 0.0001
    wait = 0.1
    step = min(MAX_V / maxlinear, MAX_W / maxangular)
    for _ in range(int(1/(step*wait))):
        joints = robot.joint_values
        movement, _, _, _ = np.linalg.lstsq(jacobian(joints, kinematics), d)
        robot.set_velocity(step * movement, duration=wait)
    robot.set_joint_targets(robot.joint_values) # sets velocity to 0

def ik(robot, kinematics, target_pos, target_rot, start_joints=None):
    epsilon_pos = 0.2
    epsilon_rot = 0.01
    curr = start_joints.copy() if start_joints is not None else robot.joint_values
    lr = 0.01
    limits = robot.joint_limits
    # maxtime = 0
    for i in range(10000):
        # start = time.time()
        pos, rot = fk(curr, kinematics)
        delta = np.hstack((target_pos - pos, matrix_to_axis_angle(target_rot @ rot.T)))
        if np.linalg.norm(delta[:3]) < epsilon_pos and np.linalg.norm(delta[3:]) < epsilon_rot:
            break
        movement, _, _, _ = np.linalg.lstsq(jacobian(curr, kinematics), delta)
        update = movement * lr
        curr += update
        for j in range(7): # clip at limits
            curr[j] = np.clip(
                curr[j],
                limits[j, 0],
                limits[j, 1]
            )
    print("ik iterations:", i)
    return curr

def run_ik_positions():
    pos1 = np.array([500, 0, 0])
    rot1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    pos2 = np.array([600, 0, 300])
    rot2 = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    pos3 = np.array([400, 200, 250])
    rot3 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    input("Hit enter to run IK for position 1")
    joints = ik(robot, kinematics, pos1, rot1)
    robot.set_joint_targets(joints, wait=True)
    input("Hit enter to run IK for position 2")
    joints = ik(robot, kinematics, pos2, rot2)
    robot.set_joint_targets(joints, wait=True)
    input("Hit enter to run IK for position 3")
    joints = ik(robot, kinematics, pos3, rot3)
    robot.set_joint_targets(joints, wait=True)

def grasp_lightsaber():
    input("Hit enter to open the gripper")
    robot.grip(1)
    retry = input("Hit enter to use saved joint angles. Type new to move the arm to new joint angles: ") == "new"
    if retry:
        robot.free_drive()
        input("move the arm slightly above the lightsaber, then hit enter")
        joints = robot.joint_values
        print("Current joint angles:", joints)
        dist = float(input("Enter distance to descend in cm: ")) * 10
    else:
        joints = [0, 0, 0, 0, 0, 0, 0] # home pose
        dist = 50
    robot.set_joint_targets(joints, wait=True)
    ikDiff(robot, kinematics, np.array([0,0,-dist,0,0,0]))
    robot.grip(0)
    ikDiff(robot, kinematics, np.array([0,0,dist+80,0,0,0]))

def xyz_translation():
    if isinstance(robot, RealXArm7): # only run free drive on real arm
        robot.free_drive()
        input("Starting free drive. Hit enter to quit")
        robot.end_free_drive()
        print("ended free drive")
    input("hit enter to move in z")
    ikDiff(robot, kinematics, np.array([0,0,100,0,0,0]))
    input("hit enter to move in y")
    ikDiff(robot, kinematics, np.array([0,100,0,0,0,0]))
    input("hit enter to move in x")
    ikDiff(robot, kinematics, np.array([100,0,0,0,0,0]))
    input("hit enter to rotate by pi/3")
    ikDiff(robot, kinematics, np.array([0,0,0,0,0,np.pi/3]))

def tipFrame(color, kinematics):
    #get lightsaber frames
    lsFrames = None
    while lsFrames is None:
        lsFrames = detector.query(color)
        time.sleep(0.1)# prevents camera stall
    lsFrames *= 1000

    #use forward kinematics to get end effector frames
    p_ee, rot_ee = fk(robot.joint_values,kinematics)

    #find which lightsaber frame is further from the end effector frame
    diff1 = np.linalg.norm(lsFrames[0] - p_ee)
    diff2 = np.linalg.norm(lsFrames[1] - p_ee)

    #find transform ee->tip by doing T^-1 (base ->ee) * T (base->tip)
    if diff1 > diff2:
        tip, handle = lsFrames[0], lsFrames[1]
    else:
        tip, handle = lsFrames[1], lsFrames[0]

    # z axis: handle -> tip
    z = tip - handle
    z = z / np.linalg.norm(z)

    # y axis: ee's y axis projected perpendicular to z
    y_ee = rot_ee[:, 1]
    y = y_ee - np.dot(y_ee, z) * z
    y = y / np.linalg.norm(y)

    # x axis completes right-handed frame
    x = np.cross(y, z)

    # build T_base->tip
    T_base_tip = np.eye(4)
    T_base_tip[:3, 0] = x
    T_base_tip[:3, 1] = y
    T_base_tip[:3, 2] = z
    T_base_tip[:3, 3] = tip

    # T_ee->tip = inv(T_base->ee) @ T_base->tip
    Teetp = np.vstack((np.hstack((rot_ee.T, -rot_ee.T @ p_ee[:, np.newaxis])), np.array([[0,0,0,1]]))) @ T_base_tip
    print("Teetp", Teetp)
    return Teetp

def tip_movements(robot):
    color = None
    color = input("enter lightsaber color: ").strip()

    # get transform
    Teetp = tipFrame(color, kinematics)

    #get into initial postition and find joint angles
    input("hit enter to move up 150mm in z (to clear the table in next move)")
    ikDiff(robot, kinematics, np.array([0,0,150,0,0,0]))
    # time.sleep(1) # I don't think this is needed since ikDiff won't return until done, but unteseted without
    
    #find joint angles necessary for vertical
    eeJoints = np.array(robot.joint_values,dtype = float)
    eePos , eeRot = fk(eeJoints, kinematics)

    saberForm =  Teetp[:3,2] * -1 #CHANGE FOR MILESTONE 3, hardcoding which way saber is pointed

    #gets saber z axis in base frame
    d0 = eeRot @ saberForm
    targetDir = np.array([0,0,1], dtype = float)

    # Calculate rotation needed to align saber with vertical
    v = np.cross(d0, targetDir)
    c = np.dot(d0, targetDir)
    s = np.linalg.norm(v)

    vx = np.array([[0, -v[2], v[1]],
                   [v[2], 0, -v[0]],
                   [-v[1], v[0], 0]])
    Ralign = np.eye(3) + vx + vx @ vx * ((1-c)/(s**2))
    targetRot = Ralign @ eeRot
    vertJoints = ik(robot, kinematics, eePos, targetRot)
    input("hit enter to move to vertical")

    #move to vertical position
    robot.set_joint_targets(vertJoints, wait=True)
    # time.sleep(8) # I dont think this is needed since wait=True but untested without
    
    #find stuff for horizontal
    eeJoints = np.array(robot.joint_values,dtype = float)
    eePos , eeRot = fk(eeJoints, kinematics)
    d0 = eeRot @ saberForm
    d0 /= np.linalg.norm(d0)

    
    targetDir = np.array([0,1,0],dtype=float)
    # Calculate rotation needed to align saber with horizontal
    v = np.cross(d0, targetDir)
    c = np.dot(d0, targetDir)
    s = np.linalg.norm(v)

    vx = np.array([[0, -v[2], v[1]],
                   [v[2], 0, -v[0]],
                   [-v[1], v[0], 0]])
    Ralign = np.eye(3) + vx + vx @ vx * ((1-c)/(s**2))
    targetRot = Ralign @ eeRot
    horzJoints = ik(robot, kinematics, eePos, targetRot)
    input("hit enter to move to horizontal")
    robot.set_joint_targets(horzJoints, wait=True)
    # time.sleep(5) # I dont think this is needed since wait=True but untested without

def ikTip(Ttpee, robot, kinematics, target_pos, target_rot, start_joints=None):
    # back off tip then call ik
    target = np.eye(4)
    target[:3,:3] = target_rot
    target[:3,3] = target_pos
    ee = target @ Ttpee
    ee_pos = ee[:3,3]
    ee_rot = ee[:3,:3]
    #print("ee_pos", ee_pos)
    joints = ik(robot, kinematics, ee_pos, ee_rot, start_joints)
    return joints

def writePlane(detector, color):
    c = np.empty((0,3))
    for i in range(0,10,1):
        while True:
            frames = detector.query(color)
            if frames is not None:
                break
            time.sleep(0.1)
        c=np.append(c, [frames[1]], axis=0)
        c=np.append(c, [frames[0]], axis=0)
        time.sleep(.5)
    center = c
    centeroid = np.mean(center, axis=0)
    _,_,V= np.linalg.svd(center-centeroid)
    n=V[-1,:]
    d= np.dot(n, centeroid)
    plane = np.append(n,-d)
    detector.draw_plane(plane)
    plane *= 1000
    print("Plane equation: ", n, " * x = ",-d)
    print("Normal is: ", n, "d is ", -d*1000, "mm")
    ZAxis = np.array([0,0,1])
    normal = n/np.linalg.norm(n)
    vector1 = np.cross(normal, ZAxis)
    vector2 = np.cross(normal, vector1)
    return plane, centeroid * 1000, normal, vector1, vector2

    
def poseOfLightsaber(detector, color):
    c = np.empty((0,3))
    for i in range(0,5,1):
        frames = None
        while frames is None:
            frames = detector.query(color)
            time.sleep(0.1) # prevents camera stall
        c=np.append(c, [frames[1]], axis=0)
        c=np.append(c, [frames[0]], axis=0)
    center = c
    centeroid = np.mean(center, axis=0)
    return centeroid
    

def lerp(Ttpee, q0, tip1, tip_rot):
    # call this using points on plane
    step = 1 # mm
    p0, rot = fk(q0, kinematics)
    target = np.eye(4)
    target[:3,:3] = tip_rot
    target[:3,3] = tip1
    p1 = (target @ Ttpee)[:3,3]
    diff = p1 - p0
    print("p1", p1)
    print("diff:", diff)

    steps = int(np.linalg.norm(diff) / step)
    trajectory = [q0]
    prev = q0
    move = diff / steps
    input("start lerp")
    for i in range(1, steps):
        qnew = ik(robot, kinematics, p0+move*i, rot, start_joints=prev)
        trajectory.append(qnew)
        prev = qnew
    input("finish lerp")
    return trajectory

def lerp2(Ttpee, q0, tip1, tip_rot, reverse=True):
    p0, rot = fk(q0, kinematics)
    target = np.eye(4)
    target[:3,:3] = tip_rot
    target[:3,3] = tip1
    p1 = (target @ Ttpee)[:3,3]
    diff = p1 - p0

    timestep = 0.01
    maxVel = 60 #mm/s
    avgVel = 2/3 * maxVel
    totalDist = np.linalg.norm(diff)
    direction = diff / totalDist
    print("totalDist:", totalDist)
    totalTime = totalDist / avgVel
    print("total time: ", totalTime)
    thirdTime = totalTime / 3
    acc = maxVel / thirdTime
    traj = [q0] 
    currT = 0

    start = time.time()
    while currT < thirdTime:
        # accelerating
        dist = 1/2 * acc * currT**2
        p = p0 + direction * dist
        joints = ik(robot, kinematics, p, rot, start_joints=traj[-1])
        traj.append(joints)
        currT += timestep

    end = time.time()
    print(f"computed acceleration phase in {end-start} seconds")
    start = end
    accDist = 1/2 * acc * thirdTime**2

    while currT < 2*thirdTime:
        # max velocity
        dist = accDist + (currT - thirdTime) * maxVel
        p = p0 + direction * dist
        joints = ik(robot, kinematics, p, rot, start_joints=traj[-1])
        traj.append(joints)
        currT += timestep

    end = time.time()
    print(f"computed constant vel phase in {end-start} seconds")
    start = end
    constDist = accDist + thirdTime * maxVel

    while currT < totalTime:
        # decelerating
        dist = constDist + maxVel * (currT - 2*thirdTime) - 1/2 * acc * (currT - 2*thirdTime)**2
        p = p0 + direction * dist
        joints = ik(robot, kinematics, p, rot, start_joints=traj[-1])
        traj.append(joints)
        currT += timestep

    end = time.time()
    print(f"computed deceleration phase in {end-start} seconds")
    start = end

    for joints in traj:
        robot.servo_joints(joints)
        time.sleep(timestep)

    if reverse:
        for joints in traj[::-1]:
            robot.servo_joints(joints)
            time.sleep(timestep)
    return None

def circle(file, Ttpee, centroid, normal, xaxis, yaxis, radius, startup, extrahalf=False):
    if np.linalg.norm(centroid) < np.linalg.norm(centroid + normal):
        # normal points out
        pass
    else:
        # normal points in
        normal = -normal
    target_rot = axis_to_matrix(normal)

    start = centroid + (yaxis if startup else -yaxis) * radius
    target = np.eye(4)
    target[:3,:3] = target_rot
    target[:3,3] = start
    ee = target @ Ttpee
    ee_pos = ee[:3,3]
    ee_rot = ee[:3,:3]
    joints = ik(robot, kinematics, ee_pos, ee_rot)
    robot.set_joint_targets(joints, wait=True)

    timestep = 0.01
    maxVel = 200 #mm/s
    avgVel = 2/3 * maxVel
    circumference = 2*np.pi*radius * (3/2 if extrahalf else 1)
    # direction = diff / totalDist
    print("circumference:", circumference)
    totalTime = circumference / avgVel
    print("total time: ", totalTime)
    thirdTime = totalTime / 3
    acc = maxVel / thirdTime
    print("old centroid:", centroid)
    hcentroid = np.eye(4)
    hcentroid[:3, 3] = centroid
    hcentroid[:3, 0] = xaxis
    hcentroid[:3, 1] = yaxis
    hcentroid[:3, 2] = normal
    hcentroid = hcentroid @ Ttpee
    centroid = hcentroid[:3, 3]
    print("new centroid:", centroid)
    
    traj = [robot.joint_values] 
    currT = 0

    start = time.time()
    while currT < thirdTime:
        # accelerating
        dist = 1/2 * acc * currT**2
        radians = dist / radius + (np.pi/2 if startup else -np.pi/2)
        x = np.cos(radians) * radius
        y = np.sin(radians) * radius
        p = centroid + x * xaxis + y * yaxis
        joints = ik(robot, kinematics, p, ee_rot, start_joints=traj[-1])
        traj.append(joints)
        currT += timestep

    end = time.time()
    print(f"computed acceleration phase in {end-start} seconds")
    start = end
    accDist = 1/2 * acc * thirdTime**2

    while currT < 2*thirdTime:
        # max velocity
        dist = accDist + (currT - thirdTime) * maxVel
        radians = dist / radius + (np.pi/2 if startup else -np.pi/2)
        x = np.cos(radians) * radius
        y = np.sin(radians) * radius
        p = centroid + x * xaxis + y * yaxis
        joints = ik(robot, kinematics, p, ee_rot, start_joints=traj[-1])
        traj.append(joints)
        currT += timestep

    end = time.time()
    print(f"computed constant vel phase in {end-start} seconds")
    start = end
    constDist = accDist + thirdTime * maxVel

    while currT < totalTime:
        # decelerating
        dist = constDist + maxVel * (currT - 2*thirdTime) - 1/2 * acc * (currT - 2*thirdTime)**2
        radians = dist / radius + (np.pi/2 if startup else -np.pi/2)
        x = np.cos(radians) * radius
        y = np.sin(radians) * radius
        p = centroid + x * xaxis + y * yaxis
        joints = ik(robot, kinematics, p, ee_rot, start_joints=traj[-1])
        traj.append(joints)
        currT += timestep

    end = time.time()
    print(f"computed deceleration phase in {end-start} seconds")
    start = end

    for joints in traj:
        for j in joints:
            file.write(str(j) + " ")
        file.write("\n")

    for joints in traj:
        robot.servo_joints(joints)
        time.sleep(timestep)

    return None

def trapTraj2(traj):
    # this takes a trajectory with constant distance between 
    # elems, converts it to trapezoidal trajectory with constant 
    # time between elems, then runs it with servo_joints
    # if this works, consider modifying lerp to give a constant 
    # time trajectory instead of distance so conversion is not 
    # needed
    # currently untested and not called anywhere
    timestep = 0.01
    numPoints = len(traj)
    print("numPoints:", numPoints)
    third = numPoints // 3
    maxVel = np.pi/4 #rad/s
    avgVel = 2/3 * maxVel
    totalDist = np.linalg.norm(traj[-1] - traj[0])
    print("totalDist:", totalDist)
    totalTime = totalDist / avgVel
    thirdTime = totalTime / 3
    acc = maxVel / thirdTime
    trap = []
    currT = 0
    while currT < thirdTime:
        dist = 1/2 * acc * currT**2
        print("dist:", dist)
        steps = dist / totalDist * numPoints
        i = int(np.floor(steps))
        print(i)
        extra = steps - i
        joints = traj[i] + (traj[i+1]-traj[i])*extra
        trap.append(joints)
        currT += timestep

    accDist = 1/2 * acc * thirdTime**2

    while currT < 2 * thirdTime:
        dist = accDist + (currT - thirdTime) * maxVel
        print("dist:", dist)
        steps = dist / totalDist * numPoints
        i = int(np.floor(steps))
        print(i)
        extra = steps - i
        joints = traj[i] + (traj[i+1]-traj[i])*extra
        trap.append(joints)
        currT += timestep

    constDist = 1/2 * acc * thirdTime**2 + thirdTime * maxVel
    
    while currT < totalTime:
        dist = constDist + maxVel * (currT - 2*thirdTime) - 1/2 * acc * (currT - 2*thirdTime)**2
        print("dist:", dist)
        steps = dist / totalDist * numPoints
        i = int(np.floor(steps))
        if i+1 < numPoints:
            extra = steps - i
            joints = traj[i] + (traj[i+1]-traj[i])*extra
        else:
            joints = traj[-1]
        trap.append(joints)
        currT += timestep

    for joints in trap:
        robot.servo_joints(joints)
        time.sleep(timestep)
    return None

def trapTraj(traj):
    numPoints = len(traj)
    third = numPoints // 3
    minVel = 1 ##units?
    maxVel = np.pi/4 #units??? if it breaks, change

    # increaseFactor = 1.1
    # decreaseFactor = 0.9
    ptInc = maxVel / third
    print("check if the velocity is reasonable we don't know units")
        
    # increaseVel = minVel
    # decreaseVel = maxVel
    vel = 0
    
    print("total steps:", numPoints)
    for i in range(1, numPoints):
        if (i < third):
            vel += ptInc
            diff = traj[i] - traj[i-1]
            maxAngle = np.max(np.abs(diff))
            t = maxAngle / vel
            robot.set_joint_targets(traj[i], vel, wait=False)
            time.sleep(t)
        elif (i < 2*third):
            diff = traj[i] - traj[i-1]
            maxAngle = np.max(np.abs(diff))
            t = maxAngle / vel
            robot.set_joint_targets(traj[i], vel, wait=False)
            time.sleep(t)
        else:
            diff = traj[i] - traj[i-1]
            maxAngle = np.max(np.abs(diff))
            t = maxAngle / max(vel, ptInc)
            robot.set_joint_targets(traj[i], vel, wait=False)
            time.sleep(t)
            vel -= ptInc
        print("i:", i, "\tvel:", vel, "\ttime:", t)
        # increaseVel = minVel * i * increaseFactor
        # decreaseVel = maxVel * i * decreaseFactor
    return None

def slerp(normal, vector1, q0, normal_angle, polar_angle, Ttpee, Teetp, centroid):
    # TODO: get quaternion for current config

    offset_rotation = axis_angle_to_matrix(vector1, np.pi/12)
    if np.linalg.norm(centroid) < np.linalg.norm(centroid + normal):
        # normal points out
        pass
    else:
        # normal points in
        normal = -normal
    normal_mat = axis_to_matrix(normal)
    
    new_rot = offset_rotation@normal_mat

    print("new rotation, ", new_rot)
    print("centroid ", centroid)
    print("offset rotation ", offset_rotation)

    joints = ikTip(Ttpee, robot, kinematics, centroid, new_rot)
    robot.set_joint_targets(joints, wait=True)
    q0 = robot.joint_values
    p0, r0 = fk(q0, kinematics)
    print("p0:", p0)
    print("r0:", r0) 

    # polar_rotation = axis_angle_to_matrix(vector1, polar_angle)
    # print(polar_rotation)
    
    # new_polar_rot = polar_rotation@normal_mat

    # print("new rotation, ", new_polar_rot)
    # print("centroid ", centroid)

    ee = np.eye(4)
    ee[:3,:3] = r0
    ee[:3,3] = p0
    tip = ee @ Teetp
    tipPos = tip[:3,3]
    tipRot = tip[:3,:3]
    # tipPos = Teetp[:3,3] + Teetp[:3,:3] @ p0
    # tipRot = Teetp[:3,:3] @ r0

    print("transformed rot:", Teetp[:3,:3] @ r0)
    print("transformed pos:", Teetp[:3,3] + Teetp[:3,:3] @ p0)

    #this give tip quaternion 
    quat = matrix_to_quat(tipRot)

    #different rotation approach
    # quat_polar = matrix_to_quat(new_polar_rot)
    # print("polar quat ", quat_polar)
    # print("quat ", quat)
    polar_rot = np.zeros(4)
    polar_rot[0] = np.cos(polar_angle/2)
    polar_rot[1:] = vector1 * np.sin(polar_angle/2)
    print("polar quat:", polar_rot)
    quat_new = quat_mult(polar_rot, quat)
    print("quat_new:", quat_new)


    # TODO: get quaternion for final config
    normal_rot = np.zeros(4)
    normal_rot[0] = np.cos(normal_angle/2)
    normal_rot[1:] = normal * np.sin(normal_angle/2)
    quat_new = quat_mult(normal_rot,quat_new) #implement foil

    # axis1, angle1, = quat_to_axis_angle(quat)
    # print("axis1:", axis1, "angle1:", angle1)

    # axis2, angle2, = quat_to_axis_angle(quat_new)
    # print("axis2:", axis2, "angle2:", angle2)

    # TODO: iterate through steps and use ikTip

    #implementation from slides
    cosHalfAngle = quat[0]*quat_new[0] + quat[1]*quat_new[1] + quat[2]*quat_new[2] + quat[3] * quat_new[3]
    #check cos value, make sure to take shortest path, not longest
    if cosHalfAngle <0:
        quat_new, cosHalfAngle = -quat_new, -cosHalfAngle

    halfAngle = np.arccos(cosHalfAngle)
    sinHalfAngle = np.sqrt(1.0 - cosHalfAngle*cosHalfAngle)

    #iterate through time steps
    # numPoints = 1000
    # rots = np.zeros((numPoints, 4))

    #stetup variables
    timestep = 0.01
    maxVel = np.pi/8 #rad/s
    avgVel = 2/3 * maxVel

    #figure out total change in rotation and print
    totalAngle = 2 * np.arccos(np.abs(np.dot(quat, quat_new)))
    print("totalAngle:", totalAngle)
    totalTime = totalAngle / avgVel
    print("total time: ", totalTime)

    #more setup, initialize storage variables
    thirdTime = totalTime / 3
    acc = maxVel / thirdTime

    traj = [q0]
    currT = 0

    start = time.time()
    while currT < thirdTime:
        # accelerating
        dist = 1/2 * acc * currT**2
        t = dist / totalAngle

        p = np.sin((1-t) * halfAngle) / sinHalfAngle
        s = np.sin(t*halfAngle) / sinHalfAngle
        rot = quat*p + quat_new*s
        rotMat = quat_to_matrix(rot)
        jointAngles = ikTip(Ttpee, robot, kinematics, tipPos, rotMat, traj[-1])
        traj.append(jointAngles)

        currT += timestep

    end = time.time()
    print(f"computed acceleration phase in {end-start} seconds")
    start = end
    accDist = 1/2 * acc * thirdTime**2

    while currT < 2*thirdTime:
        # max velocity
        dist = accDist + (currT - thirdTime) * maxVel
        t = dist / totalAngle

        p = np.sin((1-t) * halfAngle) / sinHalfAngle
        s = np.sin(t*halfAngle) / sinHalfAngle
        rot = quat*p + quat_new*s
        jointAngles = ikTip(Ttpee, robot, kinematics, tipPos, quat_to_matrix(rot), traj[-1])
        traj.append(jointAngles)
        currT += timestep

    end = time.time()
    print(f"computed constant vel phase in {end-start} seconds")
    start = end
    constDist = accDist + thirdTime * maxVel

    while currT < totalTime:
        # decelerating
        dist = constDist + maxVel * (currT - 2*thirdTime) - 1/2 * acc * (currT - 2*thirdTime)**2
        t = dist / totalAngle
        p = np.sin((1-t) * halfAngle) / sinHalfAngle
        s = np.sin(t*halfAngle) / sinHalfAngle
        rot = quat*p + quat_new*s           
        jointAngles = ikTip(Ttpee, robot, kinematics, tipPos, quat_to_matrix(rot), traj[-1])
        traj.append(jointAngles)
        currT += timestep

    end = time.time()
    print(f"computed deceleration phase in {end-start} seconds")
    start = end
    np.savetxt("array_output.txt", traj, delimiter=", ")

    #move to start location
    robot.set_joint_targets(traj[0], wait=True)

    input("hit enter to start slerp")
    for joints in traj:
        robot.servo_joints(joints)
        time.sleep(timestep)

    return None

def trapTime(currPoint, numPoints):
    #define boundary points via 1/3rd rule
    thirdSteps = numPoints / 3

    pointsRemaining = numPoints - currPoint

    if (currPoint < thirdSteps):
        return (currPoint** 2) / (2*thirdSteps * pointsRemaining)
    elif(currPoint < numPoints - thirdSteps ):
        return(currPoint - 0.5*thirdSteps) / pointsRemaining
    elif (pointsRemaining == 0):
        return 1
    else:
        return 1 - (numPoints - currPoint)**2 / (2*thirdSteps*pointsRemaining)

def stab(Teetp, Ttpee):
    # TODO: get current tip z-axis
    # LERP or inverse differential kinematics to follow it???
    joints = robot.joint_values
    pos, rot = fk(joints, kinematics)
    ee = np.eye(4)
    ee[:3,:3] = rot
    ee[:3,3] = pos
    tip = ee @ Teetp
    tipz = tip[:3,2]
    tipz = tipz / np.linalg.norm(tipz)
    final = tip[:3,3] + tipz * 150
    lerp2(Ttpee, joints, final, tip[:3,:3], reverse=True)
    pass

def parry(TAcolor, color, detector, robot, kinematics, start_joints = None):
    # TODO: get pose of TA lightsaber
    while True:
        poseTA = poseOfLightsaber(detector, TAcolor) * 1000
        poseLightsaber = poseOfLightsaber(detector, color) * 1000
        lightsaberFrames = detector.query(color)
        # TODO: identify ee position to block using center of TA lightsaber and tip transfrom to move center of our lightsaber to theirs
        pos, rot = fk(robot.joint_values, kinematics)
        ee = pos + (poseTA-poseLightsaber)
        print("pose TA, ", poseTA)
        print('pose robot ', poseLightsaber)
        # TODO: run ik to get joint config
        joints = ik(robot,kinematics, ee, rot, start_joints)
        print(ee, joints)
        print(robot.joint_values)
        robot.set_joint_targets(joints, wait=False)

def run_trajectory_file(filename):
    timestep = 0.01
    traj = []
    with open(filename, "r", encoding="utf-8") as file:
        for line in file:
            traj.append(np.array(line.strip().split(" ")))
    robot.set_joint_targets(traj[0], wait=True)
    for joints in traj:
        robot.servo_joints(joints)
        time.sleep(timestep)

def flourish():
    # TODO
    run_trajectory_file("snowman.txt")
    timestep = 0.01
    maxVel = np.pi/4 # rad/s
    pos, rot = fk(robot.joint_values, kinematics)
    newpos = np.array([400, -200, 100])
    joints = ik(robot, kinematics, newpos, rot)
    robot.set_joint_targets(joints, wait=True)
    joints = robot.joint_values
    traj = [joints]
    sec = 1
    for _ in range(int(sec/timestep)):
        J = jacobian(joints, kinematics)
        U, S, Vt = np.linalg.svd(J)
        movement = Vt[-1]
        maxAngle = np.max(np.abs(movement))
        fact = maxVel / maxAngle
        print("fact:", fact)
        joints += movement*fact*timestep
        traj.append(joints.copy())
    for _ in range(int(sec/timestep)):
        J = jacobian(joints, kinematics)
        U, S, Vt = np.linalg.svd(J)
        movement = -Vt[-1]
        maxAngle = np.max(np.abs(movement))
        fact = maxVel / maxAngle
        print("fact:", fact)
        joints += movement*fact*timestep
        traj.append(joints.copy())

    print(traj)
    print("len:", len(traj))

    for joints in traj:
        robot.servo_joints(joints)
        time.sleep(timestep)
    ikDiff(robot, kinematics, np.array([0,0,0,0,0,np.pi/3]))
    return
    # centroid = np.array([700, 0, 100])
    # xaxis = np.array([0,1,0])
    # yaxis = np.array([0,0,1])
    # normal = np.array([1,0,0])
    # with open("snowman.txt", "w", encoding="utf-8") as file:
    #     centroid[2] = 50
    #     circle(file, Ttpee, centroid, normal, xaxis, yaxis, 100, True)
    #     centroid[2] = 225
    #     circle(file, Ttpee, centroid, normal, xaxis, yaxis, 75, False, True)
    #     centroid[2] = 350
    #     circle(file, Ttpee, centroid, normal, xaxis, yaxis, 50, False)


def interp():
        # Get tip transform
    color = input('enter robot lightsaber color: ').strip()
    Teetp = tipFrame(color, kinematics)
    Ttpee = np.linalg.inv(Teetp)
    print("Ttpee", Ttpee)
        # get plane
    TAcolor = input('enter TA lightsaber color: ').strip()
    plane, centroid, normal, vector1, vector2 = writePlane(detector, TAcolor) # abigail this function needs to return the plane somehow idk how the plane works
     #Linear interpolation
    input('hit enter to run linear interpolation')
    target_pos1, target_pos2 = (centroid + 200*vector1), (centroid -200*vector1)
    if np.linalg.norm(centroid) < np.linalg.norm(centroid + normal):
        # normal points out    Linear interpolation
        target_rot = axis_to_matrix(normal)
    else:
        # normal points in
        target_rot = axis_to_matrix(-normal)
    joints = ikTip(Ttpee, robot, kinematics, target_pos1, target_rot, start_joints=None)
    robot.set_joint_targets(joints, wait=False)
    
    lerp2(Ttpee, joints, target_pos2, target_rot)

    # SLERP
    input('hit enter to run SLERP')
    # TODO: use current position (already on plane) but rotate a bit (pi/12?) for point 1
    # slerp inputs: (normal, q0, normal_angle, polar_angle, Ttpee):
    
    slerp(normal,vector1, robot.joint_values, np.pi/3, np.pi/4, Ttpee, Teetp, centroid)
    # TODO: follow trajectory with trapezoidal velocity profile


def final_demo():
    # pick up lightsaber
   # if input("Type 'g' to grasp, enter if already grasped ") == 'g':
   #     grasp_lightsaber()
    #else:
     #   robot.grip(0)

    # Get tip transform
    #color = input('enter robot lightsaber color: ').strip()
   # Teetp = tipFrame(color, kinematics)
   # Ttpee = np.linalg.inv(Teetp)
   # print("Ttpee", Ttpee)

    # get plane
    TAcolor = input('enter TA lightsaber color: ').strip()
    plane, centroid, normal, vector1, vector2 = writePlane(detector, TAcolor) # abigail this function needs to return the plane somehow idk how the plane works
    
    #Linear interpolation
    # input('hit enter to run linear interpolation')
    # target_pos1, target_pos2 = (centroid + 200*vector1), (centroid -200*vector1)
    # if np.linalg.norm(centroid) < np.linalg.norm(centroid + normal):
    #     # normal points out    Linear interpolation
    #     target_rot = axis_to_matrix(normal)
    # else:
    #     # normal points in
    #     target_rot = axis_to_matrix(-normal)
    # joints = ikTip(Ttpee, robot, kinematics, target_pos1, target_rot, start_joints=None)
    # robot.set_joint_targets(joints, wait=False)
    # lerp2(Ttpee, joints, target_pos2, target_rot)

    # SLERP
    # input('hit enter to run SLERP')
    # TODO: use current position (already on plane) but rotate a bit (pi/12?) for point 1
    # slerp inputs: (normal, q0, normal_angle, other thing, Ttpee):
    # slerp(normal,robot.joint_values, np.pi/4, Ttpee, Teetp)
    # TODO: follow trajectory with trapezoidal velocity profile

    # Stab
    # use current position/rotation to start
    # input('hit enter to run stab')
    # stab(Teetp, Ttpee)

    # Parry
    # input('move TA lightsaber, then hit enter to parry')
    # parry(TAcolor,color,detector, robot, kinematics,start_joints=None)

    # Flourish
   # input('hit enter to run sword flourish')
   # flourish()

def drawLineForFinal(TAcolor, Ttpee):
    plane, centroid, normal, vector1, vector2 = writePlane(detector, TAcolor) # abigail this function needs to return the plane somehow idk how the plane works
    #Linear interpolation
    input('hit enter to run linear interpolation')
    target_pos1, target_pos2 = (centroid + 200*vector1), (centroid -200*vector1)
    if np.linalg.norm(centroid) < np.linalg.norm(centroid + normal):
    # normal points out    Linear interpolation
        target_rot = axis_to_matrix(normal)
    else:
    #     # normal points in
        target_rot = axis_to_matrix(-normal)
    joints = ikTip(Ttpee, robot, kinematics, target_pos1, target_rot, start_joints=None)
    robot.set_joint_targets(joints, wait=False)
    lerp2(Ttpee, joints, target_pos2, target_rot)

def final_demo():
    # pick up lightsaber
    if input("Type 'g' to grasp, enter if already grasped ") == 'g':
        grasp_lightsaber()
    else:
        robot.grip(0)

    # Get tip transform
    color = input('enter robot lightsaber color: ').strip()
    Teetp = tipFrame(color, kinematics)
    Ttpee = np.linalg.inv(Teetp)
    print("Ttpee", Ttpee)
    # draw plane
    TAcolor = input('enter TA lightsaber color: ').strip()
    writePlane(detector, TAcolor)

    input("hit enter to draw a line")
    drawLineForFinal(TAcolor, Ttpee)
    input("hit enter to draw another line")
    drawLineForFinal(TAcolor, Ttpee)

    #slerp
    input('hit enter to run SLERP')

    #stab
    input('hit enter to run stab')
    input('hit enter to run stab again')

    #parry
    input('move TA lightsaber, then hit enter to parry')
    parry(TAcolor,color,detector, robot, kinematics,start_joints=None)
    input('move TA lightsaber again, then hit enter to parry')
    parry(TAcolor,color,detector, robot, kinematics,start_joints=None)
    # Flourish
    input('hit enter to run sword flourish')
    flourish()


with Robot() as robot:
    detector = LightsaberDetector()
    robot.register_visualizer(detector)
    while True:
        mode = input("Select a mode:\n" \
        "    'free': start free drive\n" \
        "    'home': move to home pose\n" \
        "    'xyz': run translation sequence\n" \
        "    'grasp': run grasp sequence\n" \
        "    'ik': run ik positions\n" \
        "    'tip': run tip movements\n" \
        "    'plane': run write plane\n" \
        "    'final': run the final demo sequence\n "\
        "    'interp': run lerp and slerp\n" \
        "MODE: ").strip()
        if mode == 'plane':
            color = input('enter lightsaber color: ').strip()
            writePlane(detector, color)
        elif mode == 'free':
            robot.free_drive()
            input('hit enter to end free drive')
            robot.end_free_drive()
        elif mode == 'home':
            robot.set_joint_targets(np.array([0,0,0,0,0,0,0]))
        elif mode == "ik":
            run_ik_positions()
        elif mode == "tip":
            tip_movements(robot)
        elif mode == "xyz":
            xyz_translation()
        elif mode == "grasp":
            grasp_lightsaber()
        elif mode == "final":
            final_demo()
        elif mode == "interp":
            interp()
        else:
            print("No valid mode selected. Exiting")
            break
        print(f"Completed '{mode}'\n")


    
