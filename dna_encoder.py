# -*- coding: utf-8 -*-
import os
import random
import itertools
import crcmod
from typing import List, Tuple, Dict

class DNAEncoder:
    """图像二进制数据到DNA序列的编码器"""
    def __init__(self, seed=42, header_bits=32, data_bits=256):
        self.seed = seed
        self.header_bits = header_bits  # 头部比特数
        self.data_bits = data_bits      # 数据比特数
        self.segment_bits = header_bits + data_bits  # 总分段比特数
        self.header_length = 20         # 头部保护长度
        self._init_dna_mappings()

    def _init_dna_mappings(self):
        """初始化二进制到DNA序列的映射表"""
        random.seed(self.seed)
        nucleotides = ['A', 'T', 'C', 'G']
        # 生成所有可能的5-mer序列
        all_5mers = [''.join(p) for p in itertools.product(nucleotides, repeat=5)]
        random.shuffle(all_5mers)
        selected = all_5mers[:512]  # 选择前512个作为映射
        # A表和B表（交替使用避免偏置）
        self.encode_a_table = {format(i, '08b'): selected[i] for i in range(256)}
        self.encode_b_table = {format(i, '08b'): selected[i + 256] for i in range(256)}
        self._validate_mappings()

    def _validate_mappings(self):
        """验证映射表的一致性"""
        for binary, dna in self.encode_a_table.items():
            if format(int(binary, 2), '08b') != binary:
                raise RuntimeError(f"A表二进制格式错误: {binary}")
        for binary, dna in self.encode_b_table.items():
            if format(int(binary, 2), '08b') != binary:
                raise RuntimeError(f"B表二进制格式错误: {binary}")

    def binary_to_segments(self, block_idx, block_data):
        """将二进制数据分块并添加头部信息"""
        bit_sequence = ''.join(format(byte, '08b') for byte in block_data)
        total_bits = len(bit_sequence)
        
        segments = []
        info_idx = 0
        
        while info_idx * self.data_bits < total_bits:
            start = info_idx * self.data_bits
            end = start + self.data_bits
            data_bits = bit_sequence[start:end].ljust(self.data_bits, '0')  # 补齐数据位
            
            # 头部信息：块索引(16bit) + 分段索引(8bit) + CRC(4bit) + 终止位(4bit)
            block_idx_bits = format(block_idx % 65536, '016b')
            info_idx_bits = format(info_idx % 256, '08b')
            
            # 计算CRC校验
            crc8 = crcmod.predefined.Crc('crc-8')
            crc8.update(data_bits.encode())
            crc_bits = format(crc8.crcValue & 0x0F, '04b')
            
            terminal_bits = '1111'  # 终止标记
            full_segment = f"{block_idx_bits}{info_idx_bits}{crc_bits}{terminal_bits}{data_bits}"
            segments.append(full_segment)
            
            info_idx += 1
        
        return segments

    def segments_to_dna(self, segments: List[str]) -> List[str]:
        """将二进制分段转换为DNA序列"""
        dna_list = []
        for seg in segments:
            # 转换为字节数据
            byte_data = bytes([int(seg[i*8:(i+1)*8], 2) for i in range(36)])
            # 逐个字节映射为DNA
            dna_segments = []
            for idx, byte in enumerate(byte_data):
                table = self.encode_a_table if (idx % 2 == 0) else self.encode_b_table
                binary_str = format(byte, '08b')
                dna_segments.append(table[binary_str])
            dna_list.append(''.join(dna_segments))
        return dna_list

    def image_to_dna(self, compressed_image, block_processor, output_dir):
        """完整流程：从压缩图像到DNA序列"""
        data_dir = os.path.join(output_dir, 'data')
        os.makedirs(data_dir, exist_ok=True)
        
        # 保存中间结果
        binary_path = os.path.join(data_dir, 'binary.txt')
        dna_path = os.path.join(data_dir, 'dna.txt')
        with open(binary_path, 'w', encoding='utf-8') as f:
            f.write("===== 二进制数据 =====\n")
        with open(dna_path, 'w', encoding='utf-8') as f:
            f.write("===== DNA序列 =====\n")
        
        # 图像转二进制块
        blocks, image_size = block_processor.image_to_binary_blocks(compressed_image)
        block_shapes = {idx: (i, j, shape) for idx, (i, j, shape, _) in enumerate(blocks)}
        
        all_segments = []
        for block_idx, (i, j, shape, byte_data) in enumerate(blocks):
            segments = self.binary_to_segments(block_idx, byte_data)
            # 保存二进制分段信息
            with open(binary_path, 'a') as f:
                f.write(f"\n块{block_idx} 位置: ({i},{j}) 形状: {shape}\n")
                for seg_idx, seg in enumerate(segments):
                    f.write(f"  分段{seg_idx}: {seg[:30]}... (长度: {len(seg)})\n")
            all_segments.extend([(block_idx, seg, len(segments)) for seg in segments])
        
        # 二进制转DNA
        raw_dna_list = []
        seg_counter = 0
        for block_idx, segment, total_seg in all_segments:
            dna_seqs = self.segments_to_dna([segment])
            raw_dna = dna_seqs[0]
            raw_dna_list.append(raw_dna)
            
            # 保存DNA序列信息
            with open(dna_path, 'a') as f:
                if seg_counter % total_seg == 0:
                    f.write(f"\n块{block_idx} DNA序列:\n")
                f.write(f"  分段{seg_counter % total_seg}: {raw_dna[:30]}... (长度: {len(raw_dna)})\n")
            seg_counter += 1
        
        return raw_dna_list, block_shapes, image_size

    @staticmethod
    def calculate_error_probabilities(total_error_rate):
        """计算插入/删除/替换错误概率（保持比例）"""
        insert_ratio = 1
        delete_ratio = 1
        substitute_ratio = 20
        total_ratio = insert_ratio + delete_ratio + substitute_ratio
        
        base_prob = total_error_rate / total_ratio
        return {
            "column": 0,
            "pi": insert_ratio * base_prob,       # 插入概率
            "pd": delete_ratio * base_prob,       # 删除概率
            "ps": substitute_ratio * base_prob    # 替换概率
        }

    @staticmethod
    def add_channel_errors(dna_list, depth, pr_dict) -> Tuple[List[str], Dict]:
        """模拟信道错误"""
        total_errors = {'insertions': 0, 'deletions': 0, 'substitutions': 0, 'total': 0}
        noisy_dna = []
        dna_nums = len(dna_list)
        seq_nums = dna_nums * depth
        
        for _ in range(seq_nums):
            index = _ % dna_nums  # 循环选择DNA序列
            original = dna_list[index]
            # 应用信道模型（保护头部）
            noisy, errors = DNAEncoder._channel_model(original, pr_dict)
            noisy_dna.append(noisy)
            # 累计错误
            for key in ['insertions', 'deletions', 'substitutions']:
                total_errors[key] += errors[key]
        
        total_errors['total'] = sum(total_errors.values())
        return noisy_dna, total_errors

    @staticmethod
    def _channel_model(code, pr_dict):
        """信道错误模型（保护头部）"""
        header_length = 20
        if len(code) < header_length:
            return DNAEncoder._channel_model_unit(code, pr_dict)
        
        header = code[:header_length]  # 头部不引入错误
        data_part = code[header_length:]
        noisy_data, errors = DNAEncoder._channel_model_unit(data_part, pr_dict)
        return header + noisy_data, errors

    @staticmethod
    def _channel_model_unit(code, pr_dict):
        """基本信道错误单元（插入/删除/替换）"""
        del_num = ins_num = sub_num = 0
        unit_list = ["A", "T", "G", "C"]
        af_code = ""
        
        # 整列丢失概率
        if random.random() <= pr_dict["column"]:
            return "", {'insertions': 0, 'deletions': 0, 'substitutions': 0}
        
        for i in range(len(code)):
            # 插入错误
            while True:
                if random.random() <= pr_dict["pi"]:
                    af_code += random.choice(unit_list)
                    ins_num += 1
                else:
                    break
            # 删除错误
            if random.random() <= pr_dict["pd"]:
                del_num += 1
                continue
            # 替换错误
            if random.random() <= pr_dict["ps"]:
                target = random.choice([b for b in unit_list if b != code[i]])
                sub_num += 1
                af_code += target
            else:
                af_code += code[i]
        
        return af_code, {
            'insertions': ins_num, 
            'deletions': del_num, 
            'substitutions': sub_num
        }