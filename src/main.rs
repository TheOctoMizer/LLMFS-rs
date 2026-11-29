#[derive(Debug, PartialEq)]
struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides: Vec<usize> = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let strides: Vec<usize> = Self::compute_strides(&shape);
        Self {
            data: vec![0.0; size],
            shape,
            strides,
        }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let strides: Vec<usize> = Self::compute_strides(&shape);
        Self {
            data: vec![1.0; size],
            shape,
            strides,
        }
    }

    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let strides: Vec<usize> = Self::compute_strides(&shape);
        assert_eq!(data.len(), size, "Data length does not match shape");
        Self {
            data,
            shape,
            strides,
        }
    }

    fn flat_index(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "Indices length does not match tensor rank"
        );
        let mut index: usize = 0;
        for (i, &idx) in indices.iter().enumerate() {
            assert!(idx < self.shape[i], "Index out of bounds");
            index += idx * self.strides[i];
        }
        index
    }

    fn effective_strides(tensor: &Self, out_rank: usize) -> Vec<usize> {
        let mut eff = vec![0; out_rank];
        let rank_diff = out_rank - tensor.shape.len();
        for (i, &dim) in tensor.shape.iter().enumerate() {
            eff[rank_diff + i] = if dim == 1 { 0 } else { tensor.strides[i] };
        }
        eff
    }

    pub fn get(&self, indices: &[usize]) -> f32 {
        let index: usize = self.flat_index(indices);
        self.data[index]
    }

    pub fn set(&mut self, indices: &[usize], value: f32) {
        let index: usize = self.flat_index(indices);
        self.data[index] = value;
    }

    fn binary_op<F>(&self, other: &Self, op: F) -> Self
    where
        F: Fn(f32, f32) -> f32,
    {
        let out_shape = Self::broadcast_helper(&self.shape, &other.shape);
        let out_rank = out_shape.len();
        let out_strides = Self::compute_strides(&out_shape);
        let out_size: usize = out_shape.iter().product();

        let a_strides = Self::effective_strides(self, out_rank);
        let b_strides = Self::effective_strides(other, out_rank);

        let mut data = Vec::with_capacity(out_size);
        for linear_idx in 0..out_size {
            let mut rem = linear_idx;
            let mut a_idx = 0;
            let mut b_idx = 0;

            for dim in 0..out_rank {
                let coord = rem / out_strides[dim];
                rem %= out_strides[dim];
                a_idx += coord * a_strides[dim];
                b_idx += coord * b_strides[dim];
            }

            data.push(op(self.data[a_idx], other.data[b_idx]));
        }

        Self {
            data,
            shape: out_shape,
            strides: out_strides,
        }
    }

    pub fn add(&self, other_tensor: &Self) -> Self {
        self.binary_op(other_tensor, |a, b| a + b)
    }

    pub fn sub(&self, other_tensor: &Self) -> Self {
        self.binary_op(other_tensor, |a, b| a - b)
    }

    pub fn mul(&self, other_tensor: &Self) -> Self {
        self.binary_op(other_tensor, |a, b| a * b)
    }

    fn broadcast_helper(a_shape: &[usize], b_shape: &[usize]) -> Vec<usize> {
        let rank: usize = a_shape.len().max(b_shape.len());
        let mut out: Vec<usize> = vec![0; rank];

        for i in 0..rank {
            let a_dim = if i < a_shape.len() {
                a_shape[a_shape.len() - 1 - i]
            } else {
                1
            };
            let b_dim = if i < b_shape.len() {
                b_shape[b_shape.len() - 1 - i]
            } else {
                1
            };

            assert!(
                a_dim == b_dim || a_dim == 1 || b_dim == 1,
                "Incompatible shapes for broadcasting: {:?} and {:?}",
                a_shape,
                b_shape
            );
            out[rank - 1 - i] = a_dim.max(b_dim);
        }
        out
    }
}

fn main() {
    println!("Hello, world!");
}

#[cfg(test)]
mod tests {
    use super::*;

    // Testing for Tensor creation and basic functionality
    #[test]
    fn test_zeros() {
        let tensor: Tensor = Tensor::zeros(vec![2, 3]);
        assert_eq!(tensor.data.len(), 6);
        assert_eq!(tensor.get(&[1, 2]), 0.0);
    }

    #[test]
    fn test_ones() {
        let tensor: Tensor = Tensor::ones(vec![2, 3]);
        assert_eq!(tensor.data.len(), 6);
        assert_eq!(tensor.get(&[1, 2]), 1.0);
    }

    #[test]
    fn test_from_vec_strides() {
        // 2x3 matrix:
        // [1.0, 2.0, 3.0]
        // [4.0, 5.0, 6.0]
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape: Vec<usize> = vec![2, 3];
        let tensor: Tensor = Tensor::from_vec(data, shape);
        assert_eq!(tensor.get(&[0, 0]), 1.0);
        assert_eq!(tensor.get(&[0, 1]), 2.0);
        assert_eq!(tensor.get(&[0, 2]), 3.0);
        assert_eq!(tensor.get(&[1, 0]), 4.0);
        assert_eq!(tensor.get(&[1, 1]), 5.0);
        assert_eq!(tensor.get(&[1, 2]), 6.0);
    }

    #[test]
    fn test_set() {
        let mut tensor: Tensor = Tensor::zeros(vec![2, 3]);
        tensor.set(&[1, 2], 97.0);

        assert_eq!(tensor.get(&[1, 2]), 97.0);
        assert_eq!(tensor.get(&[1, 0]), 0.0);
    }

    // Catch bad inputs
    #[test]
    #[should_panic(expected = "Data length does not match shape")]
    fn test_data_length_mismatch() {
        let data: Vec<f32> = vec![];
        let shape: Vec<usize> = vec![2, 3];
        Tensor::from_vec(data, shape);
    }

    #[test]
    #[should_panic(expected = "Index out of bounds")]
    fn test_index_out_of_bounds() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape: Vec<usize> = vec![2, 3];
        let tensor: Tensor = Tensor::from_vec(data, shape);
        tensor.get(&[0, 4]);
    }

    #[test]
    fn test_scalar_tensor() {
        let tensor: Tensor = Tensor::from_vec(vec![5.0], vec![]);
        assert_eq!(tensor.get(&[]), 5.0);
    }

    #[test]
    #[should_panic(expected = "Indices length does not match tensor rank")]
    fn test_rank_mismatch() {
        let tensor: Tensor = Tensor::zeros(vec![2, 3]);
        tensor.get(&[0]);
    }

    #[test]
    fn test_3d_strides() {
        let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
        let t = Tensor::from_vec(data, vec![2, 3, 4]);
        // Index [1, 2, 3] = 1*(12) + 2*(4) + 3*(1) = 23.0
        assert_eq!(t.get(&[1, 2, 3]), 23.0);
    }

    fn assert_binary_op<F>(
        op: F,
        a: Vec<f32>,
        a_shape: Vec<usize>,
        b: Vec<f32>,
        b_shape: Vec<usize>,
        expected: Vec<f32>,
        expected_shape: Vec<usize>,
    ) where
        F: Fn(&Tensor, &Tensor) -> Tensor,
    {
        let ta = Tensor::from_vec(a, a_shape);
        let tb = Tensor::from_vec(b, b_shape);
        let actual = op(&ta, &tb);
        let want = Tensor::from_vec(expected, expected_shape);
        assert_eq!(actual, want);
    }

    #[test]
    fn test_elementwise_ops() {
        // Exact matching shapes
        assert_binary_op(
            Tensor::add,
            vec![1.0, 2.0, 3.0],
            vec![3],
            vec![4.0, 5.0, 6.0],
            vec![3],
            vec![5.0, 7.0, 9.0],
            vec![3],
        );
        assert_binary_op(
            Tensor::add,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![2, 3],
            vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            vec![2, 3],
        );

        // Trailing-dimension broadcasting: (2, 3) with (1, 3)
        assert_binary_op(
            Tensor::add,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
            vec![10.0, 20.0, 30.0],
            vec![1, 3],
            vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0],
            vec![2, 3],
        );
        assert_binary_op(
            Tensor::sub,
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            vec![2, 3],
            vec![1.0, 2.0, 3.0],
            vec![1, 3],
            vec![9.0, 18.0, 27.0, 39.0, 48.0, 57.0],
            vec![2, 3],
        );
        assert_binary_op(
            Tensor::mul,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
            vec![2.0, 3.0, 4.0],
            vec![1, 3],
            vec![2.0, 6.0, 12.0, 8.0, 15.0, 24.0],
            vec![2, 3],
        );
    }

    #[test]
    #[should_panic(expected = "Incompatible shapes for broadcasting")]
    fn test_broadcast_incompatible_shapes() {
        let t1 = Tensor::zeros(vec![2, 3]);
        let t2 = Tensor::zeros(vec![2, 2]);
        let _ = t1.add(&t2);
    }
}
