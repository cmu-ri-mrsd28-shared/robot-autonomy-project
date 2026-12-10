import argparse
from frankapy import FrankaArm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    print('Starting robot')
    fa = FrankaArm()
    print('Closing Grippers')
    fa.close_gripper()
