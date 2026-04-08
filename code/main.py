import numpy as np
from pr3_utils import *
import matplotlib.pyplot as plt
import cv2

def triangulate_stereo(lx, ly, rx, ry, K_l, K_r, extL_T_imu, extR_T_imu):
    f = K_l[0,0]
    cx = K_l[0,2]
    cy = K_l[1,2]

    T_L_to_R = np.linalg.inv(extR_T_imu) @ extL_T_imu
    b = T_L_to_R[0,3]

    d = lx - rx
    d[d == 0] = 1e-6

    Z = f * b / d
    X = (lx - cx) * Z / f
    Y = (ly - cy) * Z / f

    pts = np.vstack((X, Y, Z))

    return pts

def skew(x):
	return np.array([
        [0, -x[2], x[1]],
        [x[2], 0, -x[0]],
        [-x[1], x[0], 0]
    ])


if __name__ == '__main__':
	filename = "data/dataset02/dataset02.npy"
    
	v_t, w_t, timestamps, features, K_l, K_r, extL_T_imu, extR_T_imu = load_data(filename)
	
	N = timestamps.shape[0]

	world_T_imu = np.zeros((len(timestamps), 4, 4))
	world_T_imu[0] = np.eye(4)

	sigma = np.eye(6) * 1e-3
	Q = np.eye(6) * 1e-5

	for i in range(N - 1):
		dt = timestamps[i+1] - timestamps[i]

		xi = np.hstack((v_t[i], w_t[i]))
		xi_dt = xi * dt

		v_dt = xi_dt[:3]
		w_dt = xi_dt[3:]

		angle = np.linalg.norm(w_dt)
		magnitude = np.linalg.norm(v_dt)

		if angle < 1e-8 and magnitude < 1e-8:
			exp_xi = np.eye(4)

		elif angle < 1e-8:
			exp_xi = np.eye(4)
			exp_xi[:3, 3] = v_dt

		else:
			exp_xi = axangle2pose(xi_dt[None, :])[0]

		if not np.all(np.isfinite(exp_xi)):
			exp_xi = np.eye(4)

		world_T_imu[i+1] = world_T_imu[i] @ exp_xi

		J = np.eye(6) + axangle2adtwist(xi_dt)
		sigma = J @ sigma @ J.T + Q

	visualize_trajectory_2d(world_T_imu, "IMU EKF", show_ori=True)

	#print("Final pose:\n", world_T_imu[-1])

	#for i in range(0, len(world_T_imu), 500):
		#R = world_T_imu[i][:3, :3]
		#print(f"det(R) at {i}:", np.linalg.det(R))

	M = features.shape[1]
	landmark_map = np.full((3, M), np.nan)
	observed = np.zeros(M, dtype=bool)

	landmarks_mean = np.full((3, M), np.nan)

	landmarks_cov = np.zeros((3*M, 3*M))
	for i in range(M):
		landmarks_cov[i*3:(i+1)*3, i*3:(i+1)*3] = np.eye(3) * 1e3

	R = np.eye(2) * 2.0

	fx = K_l[0, 0]
	fy = K_l[1, 1]
	cx = K_l[0, 2]
	cy = K_l[1, 2]

	pose_cov = np.eye(6) * 1e-3
	pose_Q = np.eye(6) * 1e-5

	for t in range(N):
		zt = features[:, :, t]
		visible = zt[0, :] != -1

		if np.sum(visible) == 0:
			continue

		lx = zt[0, visible]
		ly = zt[1, visible]
		rx = zt[2, visible]
		ry = zt[3, visible]
	
		pts = triangulate_stereo(lx, ly, rx, ry, K_l, K_r, extL_T_imu, extR_T_imu)

		T_cam_to_world = world_T_imu[t] @ extL_T_imu
		pts_h = np.vstack((pts, np.ones((1, pts.shape[1]))))
		pts_world = T_cam_to_world @ pts_h
		pts_world = pts_world[:3, :]

		visible_i = np.where(visible)[0]

		for i, lm_i in enumerate(visible_i):
			z = np.array([lx[i], ly[i]])

			if np.isnan(landmarks_mean[:, lm_i]).any():
				landmarks_mean[:, lm_i] = pts_world[:, i]
				observed[lm_i] = True
				continue

			m = landmarks_mean[:, lm_i]

			T_wc = T_cam_to_world
			R_wc = T_wc[:3, :3]
			t_wc = T_wc[:3, 3]

			p_cam = R_wc.T @ (m - t_wc)
			X, Y, Zc = p_cam

			z_hat = np.array([fx*X/Zc + cx, fy*Y/Zc + cy])

			y_res = z - z_hat

			if np.linalg.norm(y_res) > 50:
				continue

			J_cam = np.array([[fx/Zc, 0, -fx*X/(Zc**2)],
                      [0, fy/Zc, -fy*Y/(Zc**2)]])
			J_pose = np.zeros((2, 6))
			J_pose[:, :3] = J_cam @ (-R_wc.T)
			J_pose[:, 3:] = J_cam @ (-R_wc.T @ skew(m - t_wc))

			S_pose = J_pose @ pose_cov @ J_pose.T + R
			S_pose += 1e-6 * np.eye(2)

			if np.linalg.cond(S_pose) > 1e12:
				continue

			K_pose = pose_cov @ J_pose.T @ np.linalg.solve(S_pose, np.eye(2))

			delta_xi = K_pose @ y_res
			delta_T = axangle2pose(delta_xi[None, :])[0]
			world_T_imu[t] = delta_T @ world_T_imu[t]

			I6 = np.eye(6)
			pose_cov = (I6 - K_pose @ J_pose) @ pose_cov @ (I6 - K_pose @ J_pose).T + K_pose @ R @ K_pose.T

			P = landmarks_cov[lm_i*3:(lm_i+1)*3, lm_i*3:(lm_i+1)*3]
			H_cam = J_cam @ R_wc.T
			S_landmark = H_cam @ P @ H_cam.T + R
			S_landmark += 1e-6 * np.eye(2)
			K_landmark = P @ H_cam.T @ np.linalg.solve(S_landmark, np.eye(2))

			landmarks_mean[:, lm_i] += K_landmark @ y_res
			I3 = np.eye(3)
			P_new = (I3 - K_landmark @ H_cam) @ P @ (I3 - K_landmark @ H_cam).T + K_landmark @ R @ K_landmark.T
			landmarks_cov[lm_i*3:(lm_i+1)*3, lm_i*3:(lm_i+1)*3] = P_new

	#print("First 5 lLandmarks:\n", landmark_map[:, :5])
	#print("Total Landmarks Observed:", np.sum(observed))

	valid = (~np.isnan(landmarks_mean[0, :])) & (np.linalg.norm(landmarks_mean, axis=0) < 100)

	fig = plt.figure()
	axes = fig.add_subplot(111, projection='3d')
	axes.scatter(
    	landmarks_mean[0, valid],
    	landmarks_mean[1, valid],
    	landmarks_mean[2, valid],
    	s=1
	)
	axes.set_xlabel('X')
	axes.set_ylabel('Y')
	axes.set_zlabel('Z')
	plt.show()

