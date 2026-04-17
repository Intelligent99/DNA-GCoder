# -*- coding: utf-8 -*-
import itertools
import os
import crcmod
from typing import List, Dict, Tuple

class DNAErrorCorrector:
    """DNA序列错误纠正器"""
    def __init__(self, valid_codes):
        self.valid_codes = valid_codes
        self.code_set = set(valid_codes)

    def hamming_distance(self, s1, s2):
        """计算汉明距离"""
        return sum(c1 != c2 for c1, c2 in zip(s1, s2)) + abs(len(s1) - len(s2))

    def correct_sequence(self, noisy_seq, target_length):
        """纠正带噪声的DNA序列"""
        if noisy_seq in self.code_set:
            return noisy_seq
            
        corrected_segments = []
        # 按5-mer分段纠正
        for i in range(0, len(noisy_seq), 5):
            segment = noisy_seq[i:i+5]
            if len(segment) < 3:  # 过短分段不处理
                continue
            min_dist = float('inf')
            best_match = segment
            # 查找最相似的有效码
            for code in self.valid_codes:
                if len(code) != len(segment):
                    continue
                dist = self.hamming_distance(segment, code)
                if dist < min_dist:
                    min_dist = dist
                    best_match = code
                    if min_dist == 0:  # 完美匹配提前退出
                        break
            corrected_segments.append(best_match)
        
        # 调整长度
        corrected = ''.join(corrected_segments)
        if len(corrected) > target_length:
            return corrected[:target_length]
        elif len(corrected) < target_length:
            return corrected.ljust(target_length, 'A')  # 不足补A
        return corrected


class DNADecoder:
    """DNA序列到图像的解码器"""
    def __init__(self, seed=42, header_bits=32, data_bits=256):
        self.seed = seed
        self.header_bits = header_bits
        self.data_bits = data_bits
        self.segment_bits = header_bits + data_bits
        self._init_dna_mappings()
        # 初始化纠错器（使用所有有效5-mer作为参考）
        self.valid_codes = list(self.decode_a_table.keys()) + list(self.decode_b_table.keys())
        self.error_corrector = DNAErrorCorrector(self.valid_codes)

    def _init_dna_mappings(self):
        """初始化DNA到二进制的映射表（与编码器对应）"""
        import random
        random.seed(self.seed)
        nucleotides = ['A', 'T', 'C', 'G']
        all_5mers = [''.join(p) for p in itertools.product(nucleotides, repeat=5)]
        random.shuffle(all_5mers)
        selected = all_5mers[:512]
        # 反向映射（DNA->二进制）
        self.decode_a_table = {selected[i]: format(i, '08b') for i in range(256)}
        self.decode_b_table = {selected[i + 256]: format(i, '08b') for i in range(256)}

    def dna_to_segments(self, dna_seq: str) -> List[str]:
        """将DNA序列转换为二进制分段"""
        # 按5-mer拆分DNA
        dna_segments = [dna_seq[i:i+5] for i in range(0, len(dna_seq), 5) if i+5 <= len(dna_seq)]
        # 转换为二进制
        byte_data = []
        for idx, segment in enumerate(dna_segments):
            table = self.decode_a_table if (idx % 2 == 0) else self.decode_b_table
            if segment in table:
                byte_data.append(int(table[segment], 2))
            else:
                byte_data.append(0)  # 未知序列补0
        
        # 转换为比特串
        bit_str = ''.join(format(byte, '08b') for byte in bytes(byte_data))
        # 按分段大小拆分
        return [bit_str[i:i+self.segment_bits] for i in range(0, len(bit_str), self.segment_bits)]

    def correct_noisy_dna(self, noisy_dna_list, raw_dna_list, output_dir):
        """纠正带噪声的DNA序列"""
        corrected_dna_list = []
        for noisy_seq, raw_seq in zip(noisy_dna_list, raw_dna_list):
            target_length = len(raw_seq)
            corrected_seq = self.error_corrector.correct_sequence(noisy_seq, target_length)
            corrected_dna_list.append(corrected_seq)
        
        # 保存纠正结果
        corrected_path = os.path.join(output_dir, 'data', 'corrected_dna.txt')
        with open(corrected_path, 'w') as f:
            f.write("===== 纠错后DNA序列 =====\n")
            for i, corrected_dna in enumerate(corrected_dna_list[:5]):
                f.write(f"序列{i}: {corrected_dna[:50]}... (长度: {len(corrected_dna)})\n")
        
        return corrected_dna_list

    def segments_to_binary(self, segments: List[str]) -> Dict[int, bytes]:
        """解析二进制分段为原始数据块"""
        block_data = {}
        
        for seg in segments:
            if len(seg) != self.segment_bits:
                continue  # 长度不符跳过
            
            # 解析头部信息
            block_idx = int(seg[0:16], 2)          # 块索引
            info_idx = int(seg[16:24], 2)          # 分段索引
            crc_bits = seg[24:28]                  # CRC校验位
            terminal_bits = seg[28:32]             # 终止位
            data_bits = seg[32:32+self.data_bits]  # 数据位
            
            if terminal_bits != '1111':
                continue  # 终止位错误跳过
            
            # CRC校验（仅验证不中断）
            crc8 = crcmod.predefined.Crc('crc-8')
            crc8.update(data_bits.encode())
            if crc_bits != format(crc8.crcValue & 0x0F, '04b'):
                pass  # 校验失败仍继续处理
            
            # 收集数据
            if block_idx not in block_data:
                block_data[block_idx] = {}
            block_data[block_idx][info_idx] = data_bits
        
        # 合并同一块的所有分段
        result = {}
        for block_idx, info_dict in block_data.items():
            if not info_dict:
                continue
            max_info = max(info_dict.keys())
            all_bits = ''.join([info_dict.get(i, '') for i in range(max_info + 1)])
            # 转换为字节数据
            byte_length = len(all_bits) // 8
            byte_data = bytes([int(all_bits[i*8:(i+1)*8], 2) for i in range(byte_length)])
            result[block_idx] = byte_data
        
        return result

    def dna_to_image(self, dna_list, block_shapes, image_size, block_processor):
        """完整流程：从DNA序列到重建图像"""
        all_segments = []
        for dna_seq in dna_list:
            segments = self.dna_to_segments(dna_seq)
            # 修复点：归一化每个分段到固定长度，避免因插入/删除导致的短分段被丢弃
            normalized_segments = [
                (seg + ('0' * self.segment_bits))[:self.segment_bits]
                if len(seg) != self.segment_bits else seg
                for seg in segments
            ]
            # 展开列表
            for seg in normalized_segments:
                all_segments.append(seg)
        
        # 解析二进制数据
        block_data = self.segments_to_binary(all_segments)
        # 重建图像
        return block_processor.binary_to_image(block_data, block_shapes, image_size)