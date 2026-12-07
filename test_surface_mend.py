import unittest
import numpy as np
from surface_mend import repair


class Filling(unittest.TestCase):
    def setUp(self):
        y,x=np.mgrid[:27,:27]
        self.mesh=np.stack([x+100,y+100,100+.25*x*x+.13*x*y+.11*y*y],axis=-1).astype(np.float32)

    def test_curved_interior_and_preserved_measurements(self):
        gap=self.mesh.copy()
        gap[10:15,11:14]=-1
        fixed,mask,records=repair(gap)
        np.testing.assert_allclose(fixed,self.mesh,atol=6e-5)
        np.testing.assert_array_equal(fixed[mask==0],gap[mask==0])
        self.assertEqual(int((mask>0).sum()),15)
        self.assertEqual(records[0]["decision"],"filled")

    def test_open_edge_and_excess_area(self):
        gap=self.mesh.copy()
        gap[0:10,11:13] = -1
        gap[15:19,15:19] = -1
        fixed,mask,_=repair(gap,maximum=8)
        np.testing.assert_array_equal(fixed,gap)
        self.assertFalse(mask.any())

    def test_incomplete_collar_and_output_mask(self):
        gap=self.mesh.copy()
        gap[3,3] = np.nan
        gap[5,5] = -1
        fixed,mask,_=repair(gap)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(fixed,gap)

    def test_flat_surface_does_not_drift(self):
        mesh=self.mesh.copy()
        mesh[:,:,2]=100
        mesh[15,15]=[-1,10,10]
        fixed,mask,_=repair(mesh)
        self.assertEqual(int(mask[15,15]),255)
        np.testing.assert_allclose(fixed[15,15],[115,115,100],atol=0.0001)

if __name__ == "__main__":
    unittest.main()
