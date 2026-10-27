# From https://docs.booster.tech/docs/developer-guide/booster-os-python-sdk/quick-start/

from boosteros.robots.booster import BoosterRobot

robot = BoosterRobot()

info = robot.robot_info
print(f"{info.manufacturer}, {info.model}, {info.serial_number}")
# Example output: Booster Robotics, Booster K1, rivt9

mode = robot.get_mode()
print(f"mode={mode}")
# Example output: mode=prepare

joints = robot.list_joints()
print(f"joints={len(joints)}")
# Example output: joints=22

joint_states = robot.get_joint_states()
print(joint_states.names[:5])
# Example output: ['AAHead_Yaw', 'Head_Pitch', 'ALeft_Shoulder_Pitch', 'Left_Shoulder_Roll', 'Left_Elbow_Pitch']

imu = robot.get_imu()
print(imu.rpy)
# Example output: [ 1.11528370e-05  4.49275300e-02 -1.56997216e+00]

img = robot.get_image(img_type="rgb")
img.save("quickstart_rgb.jpg")
print("saved quickstart_rgb.jpg")