"""Xid 错误诊断工具：按 NVIDIA 官方 Xid 目录解析内核日志并给出即时/调查动作。对应 GPU-09 第 5 至 7 章。

真实 Linux 内核日志格式（NVIDIA Working with Xid Errors 文档）：
  NVRM: Xid (PCI:0000:03:00): 13, pid=12345, name=python3, Graphics Exception: ...
  NVRM: Xid (0000:03:00): 14, Channel 00000001
括号内为 PCI 总线:设备:功能号（不含数字 GPU 编号；对应到具体卡需结合同日志中前导的 GPU GUID 行）。

NVIDIA Xid 目录（Ampere 及更新 GPU）对每个 Xid 给出两列动作：
  - 即时动作（immediate_action）：可自动化执行的恢复动作，如 RESTART_APP、RESET_GPU、RESTART_BM、IGNORE、WORKFLOW_*。
  - 调查动作（investigative_action）：反复出现时的深入排查方向，如 WORKFLOW_DEBUG_APP、CONTACT_SUPPORT、INVESTIGATE_SW。
  - 同时出现多条 Xid 时，优先读取 Xid 154 汇总的恢复动作（None / Drain P2P / Drain and Reset / GPU Reset Required / Node Reboot Required）。

子命令：
  parse      解析内核日志中的 NVRM: Xid 行，输出按目录分级的处置动作。
  catalog    列出常用 Xid 目录条目（支持按分类或即时动作过滤）。
  simulate   生成符合真实 NVIDIA 格式的示例 Xid 日志行并诊断。

用法：
  python3 sim_xid.py parse --log /var/log/kern.log
  python3 sim_xid.py catalog --filter memory
  python3 sim_xid.py simulate --code 13 --pci 0000:03:00
  grep "NVRM: Xid" /var/log/messages | python3 sim_xid.py parse --stdin
"""
import argparse
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# NVIDIA Xid 目录（Ampere 及更新架构）
# 来源：https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html
#       https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/
XID_CATALOG: Dict[int, Dict[str, object]] = {
    8: {
        'name': 'GPU stopped processing',
        'category': 'timeout',
        'immediate_action': 'RESTART_APP',
        'investigative_action': 'INVESTIGATE_SW',
        'description': 'GPU 停止处理，常见于长时间无响应的 kernel 或系统过载',
        'common_causes': [
            '应用程序 kernel 执行过长或陷入死循环',
            '系统过载或驱动看门狗超时',
        ],
        'actions': [
            '即时动作（RESTART_APP）：重启应用进程，无需重置 GPU',
            '调查动作：检查 kernel 执行时长、宿主机负载与驱动日志上下文',
        ],
        'sample_detail': 'pid=21045, name=python3, Channel 00000010',
    },
    11: {
        'name': 'Invalid or corrupted push buffer stream',
        'category': 'buffer',
        'immediate_action': 'RESTART_APP',
        'investigative_action': 'INVESTIGATE_SW',
        'description': '无效或损坏的推送缓冲流',
        'common_causes': [
            '驱动或应用生成的命令缓冲损坏',
            '主机内存或 PCIe 传输异常',
        ],
        'actions': [
            '即时动作（RESTART_APP）：重启应用程序',
            '调查动作：检查系统内存、PCIe 错误计数，持续出现时联系支持',
        ],
        'sample_detail': 'pid=18200, name=python3, Channel 00000008',
    },
    13: {
        'name': 'Graphics Engine Exception',
        'category': 'app_or_compute',
        'immediate_action': 'RESTART_APP',
        'investigative_action': 'WORKFLOW_DEBUG_APP',
        'description': '图形/计算引擎异常，典型原因是用户程序越界访问、非法指令或非法寄存器',
        'common_causes': [
            '用户 CUDA kernel 越界访存、非法指令或寄存器错误（最常见）',
            '罕见情况下为驱动或硬件问题',
        ],
        'actions': [
            '即时动作（RESTART_APP）：重启应用程序（无需重置 GPU 或重启节点）',
            '调查步骤 1：用 Compute Sanitizer memcheck 或 cuda-gdb 复现，定位非法访问代码行',
            '调查步骤 2：设 CUDA_DEVICE_WAITS_ON_EXCEPTION=1 出错后停住，再用 cuda-gdb 挂载排查',
            '调查步骤 3：前两步无结论且问题跟着卡走，再跑 DCGM 诊断并提交 bug',
        ],
        'sample_detail': 'pid=34812, name=python3, Graphics Exception: ESR 0x405840=0xa0040800',
    },
    31: {
        'name': 'GPU memory page fault',
        'category': 'memory',
        'immediate_action': 'RESTART_APP',
        'investigative_action': 'WORKFLOW_DEBUG_APP',
        'description': 'MMU 报出的 GPU 显存页错误（访问非法地址），通常源于应用程序 bug',
        'common_causes': [
            '用户程序野指针、越界读写或释放后访问（最常见）',
            '罕见情况下为驱动或硬件页表异常',
        ],
        'actions': [
            '即时动作（RESTART_APP）：重启应用程序（无需重置 GPU）',
            '调查步骤 1：用 Compute Sanitizer memcheck 或 cuda-gdb 复现并定位代码行',
            '调查步骤 2：设 CUDA_DEVICE_WAITS_ON_EXCEPTION=1 在异常处挂起后连 cuda-gdb',
            '调查步骤 3：若伴随 Xid 48/94/95，先按显存 ECC 错误流程处置',
        ],
        'sample_detail': 'pid=34812, name=python3, Ch 00000018, intr 00000000. Faulting addr=0x0000000000000000',
    },
    32: {
        'name': 'Invalid or corrupted push buffer stream (PBDMA)',
        'category': 'pcie',
        'immediate_action': 'RESTART_APP',
        'investigative_action': 'CONTACT_SUPPORT',
        'description': 'PBDMA 收到无效或损坏的推送缓冲流，主要与 PCIe 信号质量有关，一般不是用户程序造成',
        'common_causes': [
            'PCIe 信号完整性或链路噪声问题',
            '主机系统内存或主板总线故障',
        ],
        'actions': [
            '即时动作（RESTART_APP）：重启应用并检查内核 PCIe AER 日志',
            '调查动作（CONTACT_SUPPORT）：排查 PCIe 插槽、链路降速与硬件信号质量',
        ],
        'sample_detail': 'pid=19012, name=python3, Channel ID 00000004 intr0 00040000',
    },
    43: {
        'name': 'GPU stopped processing (application software fault)',
        'category': 'app_or_compute',
        'immediate_action': 'IGNORE',
        'investigative_action': 'CONTACT_SUPPORT',
        'description': '应用程序触发软件故障而被终止，GPU 硬件仍处于健康状态',
        'common_causes': [
            '应用自身软件异常导致上下文终止',
            '常与前序应用类 Xid（如 13/31）伴随出现',
        ],
        'actions': [
            '即时动作（IGNORE）：GPU 仍健康，无需重置卡，直接排查或重跑应用',
            '调查动作：检查同时间窗口的前序 Xid；若无应用原因反复出现则联系支持',
        ],
        'sample_detail': 'pid=34812, name=python3, Ch 00000018',
    },
    45: {
        'name': 'Preemptive cleanup, due to previous errors',
        'category': 'recovery',
        'immediate_action': 'WORKFLOW_XID_45',
        'investigative_action': 'IGNORE',
        'description': '应用被终止后的驱动清理记录（Ctrl-C、sigkill、GPU 重置均会触发）',
        'common_causes': [
            '前序 Xid（如 13/31）导致进程终止后的正常清理',
            '用户主动发送 Ctrl-C / SIGKILL 终止 GPU 进程',
        ],
        'actions': [
            '即时动作（WORKFLOW_XID_45）：若与其他 Xid 同时出现，按前序 Xid 处理，无需单独处置',
            '若单独出现且伴随 NVSwitch 通信异常，按目录流程重启 Fabric Manager（RESTART_FM）',
        ],
        'sample_detail': 'pid=34812, name=python3, Ch 00000018',
    },
    48: {
        'name': 'Double Bit ECC Error',
        'category': 'ecc_memory',
        'immediate_action': 'WORKFLOW_XID_48',
        'investigative_action': 'WORKFLOW_XID_48',
        'description': '不可纠正的双比特 ECC 错误（Xid 171/172 补充区分 DRAM/SRAM）',
        'common_causes': [
            'HBM DRAM 或片上 SRAM 发生不可纠正的位翻转',
            '显存硬件退化',
        ],
        'actions': [
            '即时动作（WORKFLOW_XID_48）：单独出现时执行 RESET_GPU（nvidia-smi -r）或重启节点',
            '若与 Xid 63/64 同现，按 Drain and Reset 排空存量任务后重置 GPU',
            '调查动作：检查 nvidia-smi -q -d ROW_REMAPPER，重置后跑 DCGM r3 诊断',
        ],
        'sample_detail': 'An uncorrectable double bit error (DBE) has been detected on GPU (0x00000000)',
    },
    63: {
        'name': 'ECC page retirement or row remapping recording event',
        'category': 'ecc_memory',
        'immediate_action': 'IGNORE',
        'investigative_action': 'IGNORE',
        'description': '一条行重映射记录已成功写入 InfoROM，将在下次 GPU 重置时用硬件备用行修复',
        'common_causes': [
            '不可纠正或高频可纠正 ECC 错误触发动态页下线与行重映射挂起（pending）',
        ],
        'actions': [
            '即时动作（IGNORE）：pending 期间不受影响的应用照常运行，无需立即下线节点',
            '维护动作：并入常规维护窗口执行 GPU 重置使行重映射生效，并监控剩余备用行（最多 512 次）',
        ],
        'sample_detail': 'Row remapping pending, InfoROM updated successfully',
    },
    64: {
        'name': 'ECC page retirement or row remapper recording failure',
        'category': 'ecc_memory',
        'immediate_action': 'RESET_GPU',
        'investigative_action': 'CONTACT_SUPPORT',
        'description': '行重映射记录写入 InfoROM 失败或备用行耗尽',
        'common_causes': [
            '单个 bank 不可纠正重映射已达 8 行后再次出错，或全卡累计达 512 次上限',
            '对已重映射过的行再次触发重映射，或 InfoROM 写入异常',
        ],
        'actions': [
            '即时动作（RESET_GPU）：排空并重置该 GPU',
            '调查动作（CONTACT_SUPPORT）：检查 nvidia-smi -q -d ROW_REMAPPER failure 标志，经 Field Diagnostic 确认后走 RMA',
        ],
        'sample_detail': 'Row remapper recording failure, Remapping Failure Occurred: Yes',
    },
    74: {
        'name': 'NVLink Error',
        'category': 'nvlink',
        'immediate_action': 'WORKFLOW_NVLINK',
        'investigative_action': 'CONTACT_SUPPORT',
        'description': 'NVLink 链路或 NVSwitch 互连错误',
        'common_causes': [
            'Access NVLink 物理链路或 NVSwitch 端口故障',
            'Fabric Manager 状态异常',
        ],
        'actions': [
            '即时动作（WORKFLOW_NVLINK）：查 nvidia-smi nvlink -s 与 Fabric State，必要时重置 GPU / 排空节点',
            '调查动作（CONTACT_SUPPORT）：核对 SXid 与 Fabric Manager 日志，定位故障链路或底座',
        ],
        'sample_detail': 'NVLink: fatal error detected on link 3 (0x100000, 0x0, 0x0)',
    },
    79: {
        'name': 'GPU has fallen off the bus',
        'category': 'pcie',
        'immediate_action': 'RESTART_BM',
        'investigative_action': 'CONTACT_SUPPORT',
        'description': 'GPU 从 PCIe 总线掉线，驱动无法再访问该设备',
        'common_causes': [
            'PCIe 链路硬件故障、插槽接触不良或供电异常',
            '主板 / BMC / 散热保护导致设备掉电',
        ],
        'actions': [
            '即时动作（RESTART_BM）：重启整台裸机（单卡重置无法恢复掉线设备）',
            '调查动作（CONTACT_SUPPORT）：结合系统事件日志（SEL）与内核 PCIe 日志排查硬件，恢复后跑 DCGM r3',
        ],
        'sample_detail': 'GPU has fallen off the bus.',
    },
    92: {
        'name': 'High single-bit ECC error rate',
        'category': 'ecc_memory',
        'immediate_action': 'IGNORE',
        'investigative_action': 'CONTACT_SUPPORT',
        'description': '单比特可纠正 ECC 错误率过高（已被 ECC 纠正，但提示显存退化风险）',
        'common_causes': [
            'HBM 存储单元老化导致单比特翻转频率升高',
        ],
        'actions': [
            '即时动作（IGNORE）：单比特错误已被纠正，无需立即中断运行中作业',
            '调查动作（CONTACT_SUPPORT）：持续监控 ECC 增长速率与 ROW_REMAPPER 状态，择机跑诊断',
        ],
        'sample_detail': 'High single-bit ECC error rate detected',
    },
    94: {
        'name': 'Contained ECC error',
        'category': 'ecc_memory',
        'immediate_action': 'RESTART_APP',
        'investigative_action': 'IGNORE',
        'description': '已隔离的不可纠正 ECC 错误（Ampere+）：仅影响遇到该坏页的应用，其余负载不受影响（RST: No）',
        'common_causes': [
            'HBM 不可纠正 ECC 错误被错误隔离与动态页下线机制拦截在单个应用内',
        ],
        'actions': [
            '即时动作（RESTART_APP）：仅重启受影响的应用，无需立即重置 GPU（日志末尾为 RST: No）',
            '后续维护：检查 row remapping pending 标志，待常规维护窗口重置 GPU 完成硬件修复',
        ],
        'sample_detail': 'Contained: Graphics SM Warp Exception on (GPC 0, TPC 2, SM 0): ECC Error. RST: No',
    },
    95: {
        'name': 'Uncontained ECC error',
        'category': 'ecc_memory',
        'immediate_action': 'RESET_GPU',
        'investigative_action': 'IGNORE',
        'description': '未隔离的不可纠正 ECC 错误：可能波及同卡多个应用，必须重置 GPU（RST: Yes）',
        'common_causes': [
            '不可纠正 ECC 错误发生在无法单应用隔离的共享硬件区域（如 L2/页表/交叉开关）',
        ],
        'actions': [
            '即时动作（RESET_GPU）：终止该卡所有进程并执行 nvidia-smi -r 重置 GPU（日志末尾为 RST: Yes）',
            '恢复校验：重置后确认 pending 清除并跑 DCGM r2/r3 诊断再放回调度',
        ],
        'sample_detail': 'Uncontained: LTC (0, 0) ECC Uncorrected Error. RST: Yes',
    },
    119: {
        'name': 'GSP RPC Timeout',
        'category': 'firmware',
        'immediate_action': 'RESET_GPU',
        'investigative_action': 'INVESTIGATE_SW',
        'description': 'GSP（GPU System Processor）固件 RPC 超时',
        'common_causes': [
            'GSP 固件异常或驱动与 GSP 通信卡死',
            '宿主机高负载导致驱动超时',
        ],
        'actions': [
            '即时动作（RESET_GPU）：重置该 GPU',
            '调查动作（INVESTIGATE_SW）：收集 nvidia-bug-report.sh 日志，核对驱动与固件版本',
        ],
        'sample_detail': 'Timeout after 45 secs of waiting for RPC response from GPU0 GSP!',
    },
    120: {
        'name': 'GSP Error',
        'category': 'firmware',
        'immediate_action': 'RESET_GPU',
        'investigative_action': 'INVESTIGATE_SW',
        'description': 'GSP 固件内部错误，需重置 GPU 恢复',
        'common_causes': [
            'GSP 固件内部异常或驱动软件缺陷',
            '硬件故障导致固件进入错误态',
        ],
        'actions': [
            '即时动作（RESET_GPU）：重置该 GPU',
            '调查动作（INVESTIGATE_SW）：收集 nvidia-bug-report.sh 并检查驱动升级说明',
        ],
        'sample_detail': 'GSP Error: fatal firmware exception (0x00000001)',
    },
    154: {
        'name': 'GPU recovery action changed',
        'category': 'recovery',
        'immediate_action': 'FOLLOW_XID_154',
        'investigative_action': 'IGNORE',
        'description': '驱动汇总伴随 Xid 所需的恢复动作（None / Drain P2P / Drain and Reset / GPU Reset Required / Node Reboot Required）',
        'common_causes': [
            '不单独出现；伴随其他 Xid 给出自动化处置所需的最终恢复级别',
        ],
        'actions': [
            '自动化处置优先直接执行 Xid 154 给出的恢复动作，不必手工拼多条 Xid 规则',
            '恢复动作分级：None -> Drain P2P -> Drain and Reset -> GPU Reset Required -> Node Reboot Required',
        ],
        'sample_detail': 'GPU recovery action changed from 0x0 (None) to 0x2 (GPU Reset Required)',
    },
}

# 真实 NVIDIA Linux 内核日志 Xid 行匹配：
#   NVRM: Xid (PCI:0000:03:00): 13, pid=12345, ...
#   NVRM: Xid (0000:03:00): 14, Channel 00000001
XID_LINE_PATTERN = re.compile(
    r'NVRM:\s+Xid\s+\((?:PCI:)?([0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}(?:\.[0-9a-fA-F])?)\):\s+(\d+)(?:,\s*(.*))?'
)

XID_154_ACTIONS = (
    'None',
    'Drain P2P',
    'Drain and Reset',
    'GPU Reset Required',
    'Node Reboot Required',
)


@dataclass
class XidDiagnosis:
    code: int
    pci_addr: str
    line_raw: str
    name: str
    category: str
    immediate_action: str
    investigative_action: str
    description: str
    common_causes: List[str]
    actions: List[str]
    requires_gpu_reset_or_reboot: bool
    recovery_hint: Optional[str] = None


def parse_xid_line(line: str) -> Optional[Tuple[str, int]]:
    """从真实 Linux 内核日志行中提取 (pci_addr, xid_code)。

    支持真实 NVIDIA 日志格式：
      - 'NVRM: Xid (PCI:0000:03:00): 13, pid=12345, ...'
      - 'NVRM: Xid (0000:03:00): 14, Channel 00000001'
    """
    match = XID_LINE_PATTERN.search(line)
    if match:
        pci_addr = match.group(1)
        code = int(match.group(2))
        return pci_addr, code
    return None


def _extract_recovery_hint(code: int, raw_line: str) -> Optional[str]:
    """从日志末尾提取 RST: Yes/No 或 Xid 154 的明确恢复动作。"""
    if code == 154:
        to_match = re.search(r'to\s+0x[0-9a-fA-F]+\s*\(([^)]+)\)', raw_line, re.IGNORECASE)
        if to_match:
            target = to_match.group(1).strip()
            for act in XID_154_ACTIONS:
                if act.lower() == target.lower():
                    return act
        # 兜底：取日志中最右侧出现的已知恢复动作（避免误命中 "from ... (None)"）
        best_pos, best_act = -1, None
        lower_line = raw_line.lower()
        for act in XID_154_ACTIONS:
            pos = lower_line.rfind(act.lower())
            if pos > best_pos:
                best_pos = pos
                best_act = act
        if best_act is not None:
            return best_act
    rst_match = re.search(r'RST:\s*(Yes|No)', raw_line, re.IGNORECASE)
    if rst_match:
        return f'RST: {rst_match.group(1).capitalize()}'
    return None


def diagnose_xid(pci_addr: str, code: int, raw_line: str = '') -> XidDiagnosis:
    """按 NVIDIA Xid 目录生成诊断结果。"""
    hint = _extract_recovery_hint(code, raw_line)
    if code in XID_CATALOG:
        info = XID_CATALOG[code]
        immediate = str(info['immediate_action'])
        needs_disruptive = immediate in {'RESET_GPU', 'RESTART_BM', 'WORKFLOW_XID_48', 'WORKFLOW_NVLINK'}
        if code == 154 and hint in {'Drain and Reset', 'GPU Reset Required', 'Node Reboot Required'}:
            needs_disruptive = True
        return XidDiagnosis(
            code=code,
            pci_addr=pci_addr,
            line_raw=raw_line,
            name=str(info['name']),
            category=str(info['category']),
            immediate_action=immediate,
            investigative_action=str(info['investigative_action']),
            description=str(info['description']),
            common_causes=list(info['common_causes']),  # type: ignore[arg-type]
            actions=list(info['actions']),  # type: ignore[arg-type]
            requires_gpu_reset_or_reboot=needs_disruptive,
            recovery_hint=hint,
        )

    return XidDiagnosis(
        code=code,
        pci_addr=pci_addr,
        line_raw=raw_line,
        name=f'Unknown Xid {code}',
        category='unknown',
        immediate_action='CHECK_XID_CATALOG',
        investigative_action='CONTACT_SUPPORT',
        description='此 Xid 编号未收录在本地常用目录中，请查阅 NVIDIA 官方 Xid Catalog',
        common_causes=['查阅官方 Xid 目录并结合同时间段 dmesg 上下文与 GPU GUID 定位'],
        actions=[
            '1. grep "NVRM: Xid" 查看同时间窗口的前后 Xid（尤其关注是否有 Xid 154）',
            '2. 核对官方 Xid Catalog 确认即时动作与调查动作',
            '3. 需要上报时以 root 运行 nvidia-bug-report.sh（卡住时加 --safe-mode）',
        ],
        requires_gpu_reset_or_reboot=False,
        recovery_hint=hint,
    )


def format_diagnosis(diag: XidDiagnosis) -> str:
    """格式化诊断输出。"""
    lines = [
        '═══════════════════════════════════════════════════════════',
        f'PCI {diag.pci_addr}  Xid {diag.code}：{diag.name}',
        '═══════════════════════════════════════════════════════════',
        f'分类：{diag.category}',
        f'即时动作：{diag.immediate_action}    调查动作：{diag.investigative_action}',
    ]
    if diag.recovery_hint:
        lines.append(f'日志恢复提示：{diag.recovery_hint}')
    lines.extend([
        '',
        '含义：',
        f'  {diag.description}',
        '',
        '常见原因：',
    ])
    for cause in diag.common_causes:
        lines.append(f'  · {cause}')
    lines.append('')
    lines.append('处置与排查步骤：')
    for action in diag.actions:
        lines.append(f'  - {action}')
    lines.append('')
    return '\n'.join(lines)


def cmd_parse(args):
    """从日志或 stdin 解析并诊断 NVRM: Xid 行。"""
    lines_to_parse: List[str] = []

    if args.stdin:
        lines_to_parse = sys.stdin.readlines()
    elif args.log:
        try:
            with open(args.log, 'r', encoding='utf-8') as f:
                lines_to_parse = f.readlines()
        except FileNotFoundError:
            print(f'错误：文件 {args.log} 不存在', file=sys.stderr)
            sys.exit(1)
    else:
        print('错误：请指定 --log <path> 或 --stdin', file=sys.stderr)
        sys.exit(1)

    xids_found = []
    for line in lines_to_parse:
        parsed = parse_xid_line(line)
        if parsed:
            pci_addr, code = parsed
            xids_found.append((pci_addr, code, line.strip()))

    if not xids_found:
        print('未发现符合真实格式（NVRM: Xid (PCI:...): <code>）的 Xid 记录。')
        return

    print(f'发现 {len(xids_found)} 条 Xid 记录：')
    print()

    disruptive_count = 0
    for pci_addr, code, raw in xids_found:
        diag = diagnose_xid(pci_addr, code, raw)
        print(format_diagnosis(diag))
        if diag.requires_gpu_reset_or_reboot:
            disruptive_count += 1

    print(
        f'总结：共 {len(xids_found)} 条，其中 {disruptive_count} 条需要重置 GPU / 重启节点，'
        f'其余按目录只需重启应用或忽略并监控。'
    )


def cmd_catalog(args):
    """列出本地收录的 NVIDIA Xid 目录。"""
    print('NVIDIA GPU Xid 目录（Ampere 及更新架构，按即时动作与调查动作分类）')
    print('=' * 72)
    print()

    codes = sorted(XID_CATALOG.keys())
    if args.filter:
        f_lower = args.filter.lower()
        codes = [
            c for c in codes
            if f_lower in str(XID_CATALOG[c]['category']).lower()
            or f_lower in str(XID_CATALOG[c]['immediate_action']).lower()
        ]

    for code in codes:
        info = XID_CATALOG[code]
        print(f'Xid {code:3d}：{info["name"]}')
        print(
            f'        分类：{info["category"]:15s} '
            f'即时动作：{info["immediate_action"]:16s} '
            f'调查动作：{info["investigative_action"]}'
        )
        print(f'        {info["description"]}')
        print()


def cmd_simulate(args):
    """生成真实格式的示例 Xid 内核日志行并执行诊断。"""
    if args.code not in XID_CATALOG:
        print(f'错误：Xid {args.code} 不在目录中', file=sys.stderr)
        print(f'可用代码：{sorted(XID_CATALOG.keys())}', file=sys.stderr)
        sys.exit(1)

    pci_addr = args.pci if args.pci else f'0000:{(0x1b + args.gpu_id * 0x10) & 0xff:02x}:00'
    info = XID_CATALOG[args.code]
    example_line = f'Nov  4 10:45:23 gpu-node kernel: NVRM: Xid (PCI:{pci_addr}): {args.code}, {info["sample_detail"]}'

    print('示例内核日志行（真实 NVIDIA dmesg 格式）：')
    print(f'  {example_line}')
    print()

    diag = diagnose_xid(pci_addr, args.code, example_line)
    print(format_diagnosis(diag))


def main():
    parser = argparse.ArgumentParser(
        description='GPU Xid 错误诊断工具（按 NVIDIA 官方 Xid 目录）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest='command')

    parse_parser = subparsers.add_parser('parse', help='解析 dmesg 日志中的 NVRM: Xid 行')
    parse_parser.add_argument('--log', type=str, help='日志文件路径（如 /var/log/kern.log）')
    parse_parser.add_argument('--stdin', action='store_true', help='从标准输入读取日志')
    parse_parser.set_defaults(func=cmd_parse)

    catalog_parser = subparsers.add_parser('catalog', help='列出 Xid 目录')
    catalog_parser.add_argument('--filter', type=str, help='按分类或即时动作筛选（如 memory、ecc_memory、RESTART_APP）')
    catalog_parser.set_defaults(func=cmd_catalog)

    simulate_parser = subparsers.add_parser('simulate', help='生成真实格式的示例 Xid 日志并诊断')
    simulate_parser.add_argument('--code', type=int, required=True, help='Xid 编号（如 13, 31, 48, 79, 94, 95, 154）')
    simulate_parser.add_argument('--pci', type=str, default=None, help='PCI 地址（如 0000:03:00）')
    simulate_parser.add_argument('--gpu-id', type=int, default=0, help='未指定 --pci 时用于生成示例 PCI 地址的序号')
    simulate_parser.set_defaults(func=cmd_simulate)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
    else:
        args.func(args)


if __name__ == '__main__':
    main()
