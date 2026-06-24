import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

def count_rings_by_size(mol):
    """
    统计分子中五元环和六元环的数量（基于 SSSR）
    返回: (五元环数量, 六元环数量)
    """
    if mol is None:
        return 0, 0
    ring_info = mol.GetRingInfo()
    # AtomRings() 返回每个环的原子索引元组，长度即环的大小
    ring_sizes = [len(ring) for ring in ring_info.AtomRings()]
    ring5_count = ring_sizes.count(5)
    ring6_count = ring_sizes.count(6)
    return ring5_count, ring6_count

def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return pd.Series([None] * 13)
    
    hba = Descriptors.NumHAcceptors(mol)
    hbd = Descriptors.NumHDonors(mol)
    tpsa = Descriptors.TPSA(mol)
    mol_with_H = Chem.AddHs(mol)
    c_count = sum(1 for atom in mol_with_H.GetAtoms() if atom.GetAtomicNum() == 6)
    h_count = sum(1 for atom in mol_with_H.GetAtoms() if atom.GetAtomicNum() == 1)
    o_count = sum(1 for atom in mol_with_H.GetAtoms() if atom.GetAtomicNum() == 8)
    sssr_count = mol.GetRingInfo().NumRings()
    aromatic_rings = Lipinski.NumAromaticRings(mol)
    heavy_atoms = mol.GetNumHeavyAtoms()
    mol_weight = Descriptors.MolWt(mol)
    ring5, ring6 = count_rings_by_size(mol)
    rotatable_bonds = Lipinski.NumRotatableBonds(mol)

    return pd.Series([hba, hbd, tpsa, c_count, h_count, o_count, sssr_count, aromatic_rings,
                      heavy_atoms, mol_weight, ring5, ring6, rotatable_bonds])

# 读取数据
input_file = "dataset.xlsx"
df = pd.read_excel(input_file)

smiles_col = "SMILES"
if smiles_col not in df.columns:
    raise ValueError(f"Excel 中缺少 '{smiles_col}' 列，请检查列名")

# 计算描述符并添加到 DataFrame
df[['HBA', 'HBD', 'TPSA', 'NumC', 'NumH', 'NumO', 'NumRings', 'NumAromaticRings', 'NumHeavyAtoms',
    'MolecularWeight', 'NumRing5', 'NumRing6', 'NumRotatableBonds']] = df[smiles_col].apply(compute_descriptors)

# 保存结果
output_file = "dataset_with_descriptors.xlsx"
df.to_excel(output_file, index=False)

print(f"计算完成，结果已保存至 {output_file}")