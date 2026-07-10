#!/bin/bash

SCRIPT_PATH="$( cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 ; pwd -P )"

# Default arguments
yaml_path="./A3/cfg/default.yaml"
input=""
output=""
dataset=""
debug=""
batch_size=""
logging="INFO"
module="train"

# Loop through arguments
while [[ $# -gt 0 ]]
do
  key="$1"

  case $key in
    -y|--yaml) # load the yaml file
      yaml_path=$2
      shift # past argument
      shift # past value
    ;;
    --input) # path to input dataset
      input="--input=${2}"
      shift
      shift
    ;;
    -o|--output) # path to output directory
      output="--output=${2}"
      shift
      shift
    ;;
    --dataset) # path to output directory
      dataset="--dataset=${2}"
      shift
      shift
    ;;
    --batch_size)
      batch_size="--batch_size=${2}"
      shift
      shift
    ;;
    --gpu) # load the output path
      export CUDA_VISIBLE_DEVICES=$2
      shift
      shift
    ;;
    --debug) # debug mode
      debug="--debug"
      shift # only past argument
    ;;
    --logging) # logging level
      logging=$2
      shift
      shift
    ;;
  esac
done

python3 -m "src.$module" \
  --yaml $yaml_path \
  --logging $logging \
  $input $output $dataset $debug $batch_size
