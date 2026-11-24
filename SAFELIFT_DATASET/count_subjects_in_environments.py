import os

env1 = "video_env_1_anonymized"
env1_oblique = "video_env_1_oblique_anonymized"
env2 = "video_env_2_anonymized"
env2_oblique = "video_env_2_oblique_anonymized"
env3 = "video_env_3_anonymized"
env3_oblique = "video_env_3_oblique_anonymized"
env4 = "video_env_4_anonymized"
env4_oblique = "video_env_4_oblique_anonymized"

envs = {"env1": {"side_straight":env1, "oblique": env1_oblique},
        "env2": {"side_straight":env2, "oblique": env2_oblique},
        "env3": {"side_straight":env3, "oblique": env3_oblique},
        "env4": {"side_straight":env4, "oblique": env4_oblique}}

list_files = {}

for env, values in envs.items():
    list_env = {}
    for description, camera_type in values.items():
        list_camera = []
        for root, dirs, files in os.walk(camera_type):
            for file in files:
                if file.endswith(".mp4"):
                    list_camera.append(file)
        list_env[description] = list_camera           
    list_files[env] = list_env

for env, values in list_files.items():
    env_video_count = 0
    env_list_subjects = []
    env_video_per_subject = {}
    for description, camera in values.items():
        camera_video_count = 0
        camera_list_subjects = []
        for video in camera:
            video_name = video.split(".")[0]
            subject = video_name.split("_")[0]
            if subject not in camera_list_subjects:
                camera_list_subjects.append(subject)
            camera_video_count += 1
            if subject not in env_video_per_subject:
                env_video_per_subject[subject] = 0
            env_video_per_subject[subject] += 1
        camera_list_subjects = list(set(camera_list_subjects))
        camera_subject_count = len(camera_list_subjects)
        print(f"Camera: {env}_{description} - Number of videos: {camera_video_count} - Number of subjects: {camera_subject_count}")
        print(f"    - Number of videos per subject: {env_video_per_subject}")
        env_video_count += camera_video_count
        env_list_subjects.extend(camera_list_subjects)
    env_list_subjects = list(set(env_list_subjects))
    env_subject_count = len(env_list_subjects)
    print(f"Environment: {env} - Number of videos: {env_video_count} - Number of subjects: {env_subject_count}")