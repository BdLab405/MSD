#!/bin/bash

# 日志文件名，根据需要修改
flogName="sh_output/traininglog-yys-fuwuqi.txt"

# 定义迭代次数的数组
# epochs=(1 10 20 50 100 200 300)
#epochs=(1 100)
epochs=200


# 固定学习率
learningrate=0.003

# batch size
#batchsize=64
batchsize=64

# 要传的训练集数组
sources=(N09_M07_F10 N15_M01_F10 N15_M07_F04 N15_M07_F10)
#sources=(N09_M07_F10 N15_M07_F04 N15_M07_F10)


# 循环遍历每个source
#for source in "${sources[@]}"; do
#  # 循环遍历迭代次数，为当前source执行训练脚本
#    python SourceTrain.py  --epochs "$epochs" --lr "$learningrate" --batch-size "$batchsize" --source "$source"
#    wait
#done
python SourceTrain.py  --epochs "50" --lr "0.003" --batch-size "64" --source "N09_M07_F10"  --devices "0"
#python SourceTrain.py  --epochs "50" --lr "0.003" --batch-size "64" --source "N15_M01_F10"  --devices "1"
python SourceTrain.py  --epochs "50" --lr "0.003" --batch-size "64" --source "N15_M07_F04"  --devices "0"
#python SourceTrain.py  --epochs "50" --lr "0.003" --batch-size "64" --source "N15_M07_F10"  --devices "1"


#然后跑测试集，结果输出到“./sh_out/duoy_test_restnet.log”
#shell ./run_yys_test.sh > sh_output/test_yys_fuwuqi.log 2>&1 &

#python  SourceTest.py > sh_output/test_restnet.log 2>&1 & #跑测试

#--file "$flogName"

# nohup ./run_yys_fuwuqi.sh > sh_output/output_fuwuqi.log 2>&1 &
# tail -f sh_output/output_fuwuqi.log
# ps aux | grep run_yys.sh
# kill -9 pid
