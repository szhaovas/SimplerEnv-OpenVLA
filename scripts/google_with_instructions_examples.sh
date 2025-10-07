ckpt_path=$1
policy_model=$2
action_ensemble_temp=$3
logging_dir=$4
gpu_id=$5

declare -a ckpt_paths=(${ckpt_path})

# coke can (standing)
EvalSim() {
  echo ${ckpt_path} ${ENV_NAME}

  CUDA_VISIBLE_DEVICES=${gpu_id} python simpler_env/main_inference.py --policy-model ${policy_model} --policy-setup google_robot --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} \
    --robot google_robot_static \
    --control-freq 3 --sim-freq 513 --max-episode-steps ${MAX_EPISODE_STEPS} \
    --env-name GraspSingleOpenedCokeCanInScene-v0 --scene-name google_pick_coke_can_1_v4 \
    --robot-init-x 0.35 0.35 1 --robot-init-y 0.20 0.20 1 \
    --obj-init-x -0.35 -0.12 2 --obj-init-y -0.02 0.22 5 \
    --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    --instruction "${instruction}" \
    ${EXTRA_ARGS}
}

MAX_EPISODE_STEPS=80
EXTRA_ARGS="--additional-env-build-kwargs upright=True"

declare -a instructions=(
"pick coke can" 
"scan the table for the drink container, stretch out to it, and clutch it gently" 
"swoop in on the tabletop, make contact with the coke can, and elevate it smoothly"
)

for ckpt_path in "${ckpt_paths[@]}"; do
  for instruction in "${instructions[@]}"; do
    EvalSim
  done
done

# top drawer
EvalSim2() {
  echo ${ckpt_path} ${ENV_NAME}

  CUDA_VISIBLE_DEVICES=${gpu_id} python simpler_env/main_inference.py --policy-model ${policy_model} --policy-setup google_robot --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} \
    --robot google_robot_static \
    --control-freq 3 --sim-freq 513 --max-episode-steps ${MAX_EPISODE_STEPS} \
    --env-name PlaceIntoClosedTopDrawerCustomInScene-v0 --scene-name frl_apartment_stage_simple \
    --robot-init-x 0.65 0.65 1 --robot-init-y -0.2 0.2 3 \
    --obj-init-x-range -0.08 -0.02 3 --obj-init-y-range -0.02 0.08 3 \
    --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0.0 0.0 1 \
    --instruction "${instruction}" \
    ${EXTRA_ARGS}
}

MAX_EPISODE_STEPS=200
EXTRA_ARGS="--enable-raytracing --additional-env-build-kwargs model_ids=apple"

declare -a instructions=(
"foo" 
"bar"
)

for ckpt_path in "${ckpt_paths[@]}"; do
  for instruction in "${instructions[@]}"; do
    EvalSim2
  done
done