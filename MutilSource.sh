#!/bin/bash

# 日志文件名，根据需要修改
flogName="sh_output/duoy_log-resnet"

sources=(N09_M07_F10 N15_M01_F10 N15_M07_F04 N15_M07_F10)

#python main.py --epochs "100" --devices "0" --target N15_M01_F10 >./sh_output/duoy-N15_M01_F10.txt
#wait
python main.py --epochs "100" --devices "0" --target N15_M07_F04 >sh_output/duoy-N15_M07_F04.txt
#wait
python main.py --epochs "100" --devices "0" --target N15_M07_F10 >./sh_output/duoy-N15_M07_F10.txt
#wait
python main.py --epochs "100" --devices "0" --target N09_M07_F10 >sh_output/duoy-N09_M07_F10.txt
#wait
#--devices "0"
# --devices "1"
#--devices "0"
# --devices "1"
